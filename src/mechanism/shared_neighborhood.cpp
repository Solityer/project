#include "mechanism/internal.hpp"

#include "codec.hpp"
#include "protocol/psq.hpp"
#include "protocol/weighted_sum.hpp"
#include "algebra/vector_ops.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace gatzk::mechanism::internal
{
    namespace
    {
        constexpr const char *kU = "sn/U_edge";
        constexpr const char *kVStar = "sn/V_star_edge";
        constexpr const char *kSum = "sn/Sum_node";
        constexpr const char *kHaggStar = "sn/Hagg_star_node";
        constexpr const char *kW = "sn/w_edge";
        constexpr const char *kT = "sn/T_node";
        constexpr const char *kPStar = "sn/P_star_node";
        constexpr const char *kPStarEdge = "sn/P_star_edge";
        constexpr const char *kBStar = "sn/B_star_edge";
        constexpr const char *kJStar = "sn/J_star_node";
        constexpr const char *kSourceScore = "sn/source_score_node";
        constexpr const char *kEdgeSourceScore = "sn/source_score_edge";
        constexpr const char *kProductQuotient = "sn/Q_product";
        constexpr const char *kMapNode = "sn/map/R_node";
        constexpr const char *kMapEdge = "sn/map/R_edge";
        constexpr const char *kMapEndpoint = "sn/map/endpoint";
        constexpr const char *kMapNodeQuotient = "sn/map/Q_node";
        constexpr const char *kMapEdgeQuotient = "sn/map/Q_edge";

        std::string v_label(std::size_t lane) { return "sn/V_edge/" + std::to_string(lane); }
        std::string hagg_label(std::size_t lane) { return "sn/Hagg_node/" + std::to_string(lane); }
        std::string projection_label(std::size_t lane) { return "sn/P_node/" + std::to_string(lane); }
        std::string edge_projection_label(std::size_t lane) { return "sn/P_edge/" + std::to_string(lane); }
        std::string numerator_label(std::size_t lane) { return "sn/J_node/" + std::to_string(lane); }

        std::vector<std::string> channels(const PublicStatement &statement)
        {
            return uses_shared_neighborhood(statement.variant) ? std::vector<std::string>{"shared"}
                                                               : std::vector<std::string>{"den", "agg"};
        }

        std::vector<std::string> route_labels(const std::string &stem)
        {
            return route_commitment_labels(stem);
        }

        void require(bool condition, const char *message)
        {
            if (!condition)
                throw std::runtime_error(message);
        }

        void validate_topology(const PublicStatement &s)
        {
            require(s.mechanism == Mechanism::SharedNeighborhood, "Shared Neighborhood received a different mechanism statement");
            require(s.nodes > 0 && s.edges >= s.nodes && s.graphs > 0 && s.graphs <= s.nodes && s.width > 0 && s.width <= 32 &&
                        s.node_domain_size > s.nodes && s.edge_domain_size > s.edges,
                    "Shared Neighborhood statement has an illegal workload shape");
            require(s.node_ptr.size() == s.graphs + 1 && s.edge_ptr.size() == s.graphs + 1 && s.topology.size() == s.edges,
                    "Shared Neighborhood graph pointer/topology shape mismatch");
            require(s.node_ptr.front() == 0 && s.node_ptr.back() == s.nodes && s.edge_ptr.front() == 0 && s.edge_ptr.back() == s.edges,
                    "Shared Neighborhood graph pointers have invalid endpoints");
            for (std::size_t graph = 0; graph < s.graphs; ++graph)
                require(s.node_ptr[graph] < s.node_ptr[graph + 1] && s.node_ptr[graph + 1] <= s.nodes &&
                            s.edge_ptr[graph] < s.edge_ptr[graph + 1] && s.edge_ptr[graph + 1] <= s.edges,
                        "Shared Neighborhood graph pointer range is empty or out of bounds");
            std::vector<std::size_t> indegree(s.nodes, 0);
            std::vector<bool> self_edge(s.nodes, false);
            for (std::size_t graph = 0; graph < s.graphs; ++graph)
            {
                require(s.node_ptr[graph] < s.node_ptr[graph + 1] && s.edge_ptr[graph] < s.edge_ptr[graph + 1],
                        "Shared Neighborhood graph has an empty node or edge range");
                for (std::size_t edge_index = s.edge_ptr[graph]; edge_index < s.edge_ptr[graph + 1]; ++edge_index)
                    require(s.topology[edge_index].graph == graph, "Shared Neighborhood edge pointer disagrees with edge graph id");
            }
            std::tuple<std::uint64_t, std::uint64_t> previous{};
            for (std::size_t i = 0; i < s.topology.size(); ++i)
            {
                const auto &edge = s.topology[i];
                require(edge.graph < s.graphs && edge.src >= s.node_ptr[edge.graph] && edge.src < s.node_ptr[edge.graph + 1] &&
                            edge.dst >= s.node_ptr[edge.graph] && edge.dst < s.node_ptr[edge.graph + 1],
                        "Shared Neighborhood topology contains a cross-graph or out-of-range edge");
                const auto current = std::make_tuple(edge.graph, edge.dst);
                require(i == 0 || previous <= current, "Shared Neighborhood topology is not in canonical graph/destination group order");
                previous = current;
                ++indegree[edge.dst];
                if (edge.src == edge.dst)
                    self_edge[edge.dst] = true;
            }
            for (std::size_t node = 0; node < s.nodes; ++node)
            {
                // The current statement contract includes a self-edge for every node, so every target has
                // positive public multiplicity. Keep the zero-indegree case fail-closed if that contract changes.
                require(indegree[node] == 0 || self_edge[node], "Shared Neighborhood positive-indegree node lacks its required self-edge");
                require(indegree[node] != 0, "Shared Neighborhood statement leaves a zero-indegree target unconstrained");
            }
        }

        std::vector<FieldElement> pad_to_domain(const std::vector<FieldElement> &values, std::size_t size)
        {
            if (values.size() > size)
                throw std::runtime_error("Shared Neighborhood witness exceeds its authenticated evaluation domain");
            auto result = values;
            result.resize(size, FieldElement::zero());
            return result;
        }

        struct RawWitness
        {
            std::vector<FieldElement> u;
            std::vector<std::vector<FieldElement>> v;
            std::vector<FieldElement> sum;
            std::vector<std::vector<FieldElement>> hagg;
        };

        RawWitness make_raw_witness(const ProofBuildContext &context)
        {
            const auto &s = context.statement;
            RawWitness out;
            if (context.real_input != nullptr)
            {
                const auto &w = context.real_input->witness;
                require(w.width == 8 && s.width == 8 && w.node_count == s.nodes && w.edge_count == s.edges &&
                            w.node_ptr == s.node_ptr && w.edge_ptr == s.edge_ptr,
                        "Shared Neighborhood real input does not match the formal width-8 statement");
                for (std::size_t edge = 0; edge < s.edges; ++edge)
                    require(w.edge_src_indices[edge] == s.topology[edge].src && w.edge_dst_indices[edge] == s.topology[edge].dst,
                            "Shared Neighborhood real input topology differs from the public statement");
                out.u = w.u;
                out.sum = w.sum;
                out.v.assign(s.width, std::vector<FieldElement>(s.edges, FieldElement::zero()));
                out.hagg.assign(s.width, std::vector<FieldElement>(s.nodes, FieldElement::zero()));
                for (std::size_t edge = 0; edge < s.edges; ++edge)
                    for (std::size_t lane = 0; lane < s.width; ++lane)
                        out.v[lane][edge] = w.weighted_edge_features[edge][lane];
                for (std::size_t node = 0; node < s.nodes; ++node)
                    for (std::size_t lane = 0; lane < s.width; ++lane)
                        out.hagg[lane][node] = w.aggregate_pre_activation[node][lane];
                return out;
            }
            out.u = derive_witness_fields(context.witness_seed, kU, s.edges);
            out.v.reserve(s.width);
            out.hagg.assign(s.width, std::vector<FieldElement>(s.nodes, FieldElement::zero()));
            out.sum.assign(s.nodes, FieldElement::zero());
            std::vector<FieldElement> indegree(s.nodes, FieldElement::zero());

            for (std::size_t lane = 0; lane < s.width; ++lane)
                out.v.push_back(derive_witness_fields(context.witness_seed, v_label(lane), s.edges));

            for (std::size_t edge_index = 0; edge_index < s.edges; ++edge_index)
            {
                const auto &edge = s.topology[edge_index];
                const auto dst = static_cast<std::size_t>(edge.dst);
                out.sum[dst] += out.u[edge_index];
                indegree[dst] += FieldElement::one();
                for (std::size_t lane = 0; lane < s.width; ++lane)
                    out.hagg[lane][dst] += out.v[lane][edge_index];
            }
            for (std::size_t node = 0; node < s.nodes; ++node)
            {
                if (indegree[node].is_zero())
                {
                    if (!out.sum[node].is_zero())
                        throw std::runtime_error("zero-indegree node has a nonzero denominator target");
                    for (std::size_t lane = 0; lane < s.width; ++lane)
                        if (!out.hagg[lane][node].is_zero())
                            throw std::runtime_error("zero-indegree node has a nonzero aggregate target");
                }
            }
            return out;
        }

        std::vector<std::string> source_commitment_labels(const PublicStatement &s)
        {
            std::vector<std::string> labels{kU};
            const bool integer = uses_integer_numerator(s.variant);
            for (std::size_t lane = 0; lane < s.width; ++lane)
                labels.push_back(integer ? projection_label(lane) : v_label(lane));
            labels.push_back(kSum);
            for (std::size_t lane = 0; lane < s.width; ++lane)
                labels.push_back(integer ? numerator_label(lane) : hagg_label(lane));
            if (integer)
                labels.push_back(kSourceScore);
            return labels;
        }

        std::vector<std::string> shared_base_commitment_labels(const PublicStatement &s)
        {
            auto labels = source_commitment_labels(s);
            if (uses_integer_numerator(s.variant))
            {
                if (materializes_integer_edge_projection(s.variant))
                {
                    for (std::size_t lane = 0; lane < s.width; ++lane)
                        labels.push_back(edge_projection_label(lane));
                    labels.insert(labels.end(), {kPStarEdge, kJStar, kBStar});
                }
                else
                    labels.insert(labels.end(), {kPStar, kJStar, kPStarEdge, kBStar});
                labels.push_back(kEdgeSourceScore);
            }
            else
                labels.insert(labels.end(), {kVStar, kHaggStar});
            if (s.variant == Variant::Original)
            {
                labels.push_back(kW);
                labels.push_back(kT);
            }
            return labels;
        }

        std::string psq_prefix(const std::string &channel) { return "sn/psq/" + channel; }
        std::string route_prefix(const std::string &channel) { return "sn/route/" + channel; }
        std::string target_edge_label(const std::string &channel) { return "sn/target_edge/" + channel; }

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

    }

    void commit_integer_neighborhood_operands(ProofBuildContext &context)
    {
        require(context.real_input != nullptr, "integer numerator proof requires a complete real graph input");
        const auto &s = context.statement;
        const auto &w = context.real_input->witness;
        require(w.width >= s.width && w.node_count == s.nodes && w.edge_count == s.edges && w.e_src.size() == s.nodes &&
                w.node_ptr == s.node_ptr && w.edge_ptr == s.edge_ptr, "integer numerator witness shape differs from its public statement");
        std::vector<std::pair<std::size_t, std::size_t>> groups;
        std::size_t group_start = 0;
        for (std::size_t edge = 0; edge < s.edges; ++edge)
        {
            require(w.edge_src_indices.at(edge) == s.topology[edge].src && w.edge_dst_indices.at(edge) == s.topology[edge].dst,
                    "integer numerator witness edge differs from its public statement");
            if (edge != 0 && s.topology[edge - 1].dst != s.topology[edge].dst)
            {
                groups.emplace_back(group_start, edge);
                group_start = edge;
            }
        }
        groups.emplace_back(group_start, s.edges);
        const auto numerator = protocol::weighted_edge_aggregate_raw_by_destination(
            w.u_raw, w.h_prime_raw, w.edge_src_indices, w.edge_dst_indices, groups, s.nodes, "mechanism integer numerator");
        const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
        const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
        constexpr std::size_t rank = 8;
        require(context.operand_masks.empty() || context.operand_masks.size() == (2 * s.width + 3) * rank,
                "authorized integer operand mask inventory does not match the statement");
        std::size_t offset = 0;
        const auto commit_operand = [&](const std::string &label, const auto &values, const auto &domain)
        {
            if (context.operand_masks.empty())
                commit_masked_evaluations(context, label, values, domain, rank);
            else
            {
                const auto mask = context.operand_masks.subspan(offset, rank);
                offset += rank;
                commit_polynomial(context, label, make_masked_evaluation_polynomial(label, values, domain, {mask.begin(), mask.end()}));
            }
        };
        commit_operand(kU, pad_to_domain(w.u, s.edge_domain_size), edge_domain);
        for (std::size_t lane = 0; lane < s.width; ++lane)
        {
            std::vector<FieldElement> projection(s.node_domain_size, FieldElement::zero());
            for (std::size_t node = 0; node < s.nodes; ++node)
                projection[node] = w.h_prime[node][lane];
            commit_operand(projection_label(lane), projection, node_domain);
        }
        commit_operand(kSum, pad_to_domain(w.sum, s.node_domain_size), node_domain);
        for (std::size_t lane = 0; lane < s.width; ++lane)
        {
            std::vector<FieldElement> column(s.node_domain_size, FieldElement::zero());
            for (std::size_t node = 0; node < s.nodes; ++node)
                column[node] = FieldElement::from_signed(numerator[node * w.width + lane]);
            commit_operand(numerator_label(lane), column, node_domain);
        }
        commit_operand(kSourceScore, pad_to_domain(w.e_src, s.node_domain_size), node_domain);
    }

    namespace
    {
        void require_linear_mask_lineage(const ProofBuildContext &context, const std::string &derived_label,
                                         const std::vector<std::pair<std::string, FieldElement>> &terms)
        {
            const auto derived_it = context.objects.find(derived_label);
            if (derived_it == context.objects.end() || derived_it->second.opening_polynomial == nullptr)
                throw std::runtime_error("Shared Neighborhood derived commitment is missing opening material: " + derived_label);
            std::vector<FieldElement> expected_mask;
            for (const auto &[source_label, scalar] : terms)
            {
                const auto source_it = context.objects.find(source_label);
                if (source_it == context.objects.end() || source_it->second.opening_polynomial == nullptr)
                    throw std::runtime_error("Shared Neighborhood linear source is missing opening material: " + source_label);
                const auto &source_poly = *source_it->second.opening_polynomial;
                const auto &derived_poly = *derived_it->second.opening_polynomial;
                if (source_poly.basis != algebra::PolynomialBasis::Evaluation || derived_poly.basis != source_poly.basis ||
                    source_poly.domain == nullptr || derived_poly.domain == nullptr || source_poly.domain->name != derived_poly.domain->name ||
                    source_poly.domain->size != derived_poly.domain->size)
                    throw std::runtime_error("Shared Neighborhood linear commitment mixed incompatible source polynomial domains");
                if (expected_mask.size() < source_poly.zero_domain_blinder.size())
                    expected_mask.resize(source_poly.zero_domain_blinder.size(), FieldElement::zero());
                for (std::size_t i = 0; i < source_poly.zero_domain_blinder.size(); ++i)
                    expected_mask[i] += scalar * source_poly.zero_domain_blinder[i];
            }
            if (expected_mask.size() != 8 || derived_it->second.opening_polynomial->zero_domain_blinder != expected_mask)
                throw std::runtime_error("Shared Neighborhood derived commitment did not preserve its complete rank-8 mask lineage: " + derived_label);
        }

        using Coefficients = std::vector<FieldElement>;

        Coefficients materialize(const Polynomial &polynomial)
        {
            if (polynomial.basis == algebra::PolynomialBasis::Coefficient)
                return polynomial.values();
            if (polynomial.domain == nullptr)
                throw std::runtime_error("Shared Neighborhood polynomial has no evaluation domain");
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
                throw std::runtime_error("Shared Neighborhood quotient convolution size overflow");
            const auto product_size = lhs.size() + rhs.size() - 1;
            std::size_t ntt_size = 1;
            while (ntt_size < product_size)
            {
                if (ntt_size > std::numeric_limits<std::size_t>::max() / 2)
                    throw std::runtime_error("Shared Neighborhood quotient NTT size overflow");
                ntt_size *= 2;
            }
            Coefficients left(ntt_size, FieldElement::zero()), right(ntt_size, FieldElement::zero());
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

        Polynomial selector_polynomial(const std::string &label, const std::vector<FieldElement> &evaluations,
                                       const std::shared_ptr<algebra::RootOfUnityDomain> &domain)
        {
            return Polynomial::from_evaluations(label, evaluations, domain);
        }

        std::vector<FieldElement> group_start_selector(const PublicStatement &s)
        {
            std::vector<FieldElement> selector(s.edge_domain_size, FieldElement::zero());
            for (std::size_t edge_index = 0; edge_index < s.edges; ++edge_index)
            {
                if (edge_index == 0 || s.topology[edge_index - 1].graph != s.topology[edge_index].graph ||
                    s.topology[edge_index - 1].dst != s.topology[edge_index].dst)
                    selector[edge_index] = FieldElement::one();
            }
            return selector;
        }

        std::vector<FieldElement> group_end_selector(const PublicStatement &s, const std::vector<FieldElement> &starts)
        {
            std::vector<FieldElement> selector(s.edge_domain_size, FieldElement::zero());
            for (std::size_t edge_index = 0; edge_index < s.edges; ++edge_index)
                if (edge_index + 1 == s.edges || !starts[edge_index + 1].is_zero())
                    selector[edge_index] = FieldElement::one();
            return selector;
        }

        std::vector<FieldElement> valid_edge_selector(const PublicStatement &s)
        {
            std::vector<FieldElement> selector(s.edge_domain_size, FieldElement::zero());
            std::fill(selector.begin(), selector.begin() + static_cast<std::ptrdiff_t>(s.edges), FieldElement::one());
            return selector;
        }

        std::vector<FieldElement> edge_target_values(const PublicStatement &s, const std::vector<FieldElement> &node_targets)
        {
            std::vector<FieldElement> values(s.edges, FieldElement::zero());
            for (std::size_t edge_index = 0; edge_index < s.edges; ++edge_index)
                values[edge_index] = node_targets.at(static_cast<std::size_t>(s.topology[edge_index].dst));
            return values;
        }

        struct Psqlabels
        {
            std::string state;
            std::string quotient_step;
            std::string quotient_terminal;
            std::string target_edge;
        };

        Psqlabels psq_labels(const std::string &channel)
        {
            const auto prefix = psq_prefix(channel);
            return Psqlabels{prefix + "/state", prefix + "/Q_step", prefix + "/Q_group_terminal", target_edge_label(channel)};
        }

        void build_and_commit_psq(ProofBuildContext &context, const std::string &channel, const std::string &weight_label,
                                  const std::vector<FieldElement> &weight_values, const std::vector<FieldElement> &node_targets,
                                  const std::vector<FieldElement> &starts, const std::vector<FieldElement> &ends)
        {
            const auto &s = context.statement;
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto labels = psq_labels(channel);
            const auto full_weight = pad_to_domain(weight_values, s.edge_domain_size);
            const auto state_values = protocol::build_group_prefix_state(full_weight, starts);
            if (!context.objects.contains(labels.target_edge))
            {
                const auto target_edge = edge_target_values(s, node_targets);
                commit_masked_evaluations(context, labels.target_edge, pad_to_domain(target_edge, s.edge_domain_size), edge_domain, 8);
            }
            commit_masked_evaluations(context, labels.state, state_values, edge_domain, 8);

            const auto valid = valid_edge_selector(s);
            const auto valid_poly = materialize(selector_polynomial("sn/selector/valid", valid, edge_domain));
            const auto start_poly = materialize(selector_polynomial("sn/selector/start", starts, edge_domain));
            const auto end_poly = materialize(selector_polynomial("sn/selector/end", ends, edge_domain));
            const auto state_poly = materialize(*context.objects.at(labels.state).opening_polynomial);
            const auto weight_poly = materialize(*context.objects.at(weight_label).opening_polynomial);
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
            auto q_step = quotient_by_domain_vanishing(Polynomial::from_coefficients(labels.quotient_step, recurrence_residual),
                                                       s.edge_domain_size, labels.quotient_step);

            const auto terminal_residual = mul_poly(end_poly, sub_poly(state_poly, target_poly));
            auto q_terminal = quotient_by_domain_vanishing(Polynomial::from_coefficients(labels.quotient_terminal, terminal_residual),
                                                           s.edge_domain_size, labels.quotient_terminal);
            commit_quotient_with_mask(context, labels.quotient_step, std::move(q_step), s.edge_domain_size);
            commit_quotient_with_mask(context, labels.quotient_terminal, std::move(q_terminal), s.edge_domain_size);
        }

        FieldElement evaluate_public_selector(const PublicStatement &s, const std::vector<FieldElement> &selector, const FieldElement &point)
        {
            const auto domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            return selector_polynomial("sn/selector/eval", selector, domain).evaluate(point);
        }

        FieldElement evaluate_opening(const ProofBuildContext &context, const std::string &label, const FieldElement &point)
        {
            const auto it = context.objects.find(label);
            if (it == context.objects.end() || it->second.opening_polynomial == nullptr)
                throw std::runtime_error("Shared Neighborhood opening source is missing: " + label);
            return it->second.opening_polynomial->evaluate(point);
        }

        void prove_psq_openings(ProofBuildContext &context, const std::string &channel, const std::string &weight_label)
        {
            const auto &s = context.statement;
            const auto labels = psq_labels(channel);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto zeta = context.transcript.challenge_excluding("sn/psq/" + channel + "/zeta",
                                                                     [&](const FieldElement &x)
                                                                     { return x.is_zero() || edge_domain->zero_polynomial_eval(x).is_zero(); });
            const auto step_group = psq_prefix(channel) + "/open/step";
            const auto next_group = psq_prefix(channel) + "/open/step_next";
            add_opening_group(context, step_group, {labels.state, weight_label, labels.quotient_step, quotient_mask_label(labels.quotient_step)},
                              {evaluate_opening(context, labels.state, zeta), evaluate_opening(context, weight_label, zeta),
                               evaluate_opening(context, labels.quotient_step, zeta),
                               evaluate_opening(context, quotient_mask_label(labels.quotient_step), zeta)},
                              zeta);
            const auto next = zeta * edge_domain->omega;
            add_opening_group(context, next_group, {labels.state, weight_label},
                              {evaluate_opening(context, labels.state, next), evaluate_opening(context, weight_label, next)}, next);

            const auto terminal_point = context.transcript.challenge_excluding("sn/psq/" + channel + "/terminal_point",
                                                                                [&](const FieldElement &x)
                                                                                { return x.is_zero() || edge_domain->zero_polynomial_eval(x).is_zero(); });
            const auto terminal_group = psq_prefix(channel) + "/open/group_terminal";
            add_opening_group(context, terminal_group,
                              {labels.state, labels.target_edge, labels.quotient_terminal, quotient_mask_label(labels.quotient_terminal)},
                              {evaluate_opening(context, labels.state, terminal_point), evaluate_opening(context, labels.target_edge, terminal_point),
                               evaluate_opening(context, labels.quotient_terminal, terminal_point),
                               evaluate_opening(context, quotient_mask_label(labels.quotient_terminal), terminal_point)},
                              terminal_point);
        }

        bool verify_psq_openings(ProofVerifyContext &context, const std::string &channel, const std::string &weight_label)
        {
            const auto &s = context.statement;
            const auto labels = psq_labels(channel);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto starts = group_start_selector(s);
            const auto ends = group_end_selector(s, starts);
            const auto valid = valid_edge_selector(s);
            const auto zeta = context.transcript.challenge_excluding("sn/psq/" + channel + "/zeta",
                                                                     [&](const FieldElement &x)
                                                                     { return x.is_zero() || edge_domain->zero_polynomial_eval(x).is_zero(); });

            const auto step_group_label = psq_prefix(channel) + "/open/step";
            const auto next_group_label = psq_prefix(channel) + "/open/step_next";
            const auto &step_group = required_opening_group(context.proof, step_group_label);
            const auto &next_group = required_opening_group(context.proof, next_group_label);
            if (!verify_opening_group(context, step_group_label,
                                      {labels.state, weight_label, labels.quotient_step, quotient_mask_label(labels.quotient_step)}, zeta))
                return false;
            const auto next = zeta * edge_domain->omega;
            if (!verify_opening_group(context, next_group_label, {labels.state, weight_label}, next))
                return false;

            const auto state = required_opening_value(step_group, labels.state);
            const auto weight = required_opening_value(step_group, weight_label);
            const auto quotient = required_opening_value(step_group, labels.quotient_step);
            const auto quotient_mask = required_opening_value(step_group, quotient_mask_label(labels.quotient_step));
            const auto state_next = required_opening_value(next_group, labels.state);
            const auto weight_next = required_opening_value(next_group, weight_label);
            const auto q_valid_next = evaluate_public_selector(s, valid, next);
            const auto q_new_next = evaluate_public_selector(s, starts, next);
            const auto grouped_next = q_new_next * weight_next + (FieldElement::one() - q_new_next) * (state + weight_next);
            const auto expected_next = (FieldElement::one() - q_valid_next) * state + q_valid_next * grouped_next;
            const auto step_vanishing = edge_domain->zero_polynomial_eval(zeta);
            if (step_vanishing * (quotient - step_vanishing * quotient_mask) != state_next - expected_next)
                return false;

            const auto terminal_point = context.transcript.challenge_excluding("sn/psq/" + channel + "/terminal_point",
                                                                                [&](const FieldElement &x)
                                                                                { return x.is_zero() || edge_domain->zero_polynomial_eval(x).is_zero(); });
            const auto terminal_label = psq_prefix(channel) + "/open/group_terminal";
            const auto &terminal_group = required_opening_group(context.proof, terminal_label);
            if (!verify_opening_group(context, terminal_label,
                                      {labels.state, labels.target_edge, labels.quotient_terminal,
                                       quotient_mask_label(labels.quotient_terminal)}, terminal_point))
                return false;
            const auto terminal_state = required_opening_value(terminal_group, labels.state);
            const auto target = required_opening_value(terminal_group, labels.target_edge);
            const auto terminal_quotient = required_opening_value(terminal_group, labels.quotient_terminal);
            const auto terminal_mask = required_opening_value(terminal_group, quotient_mask_label(labels.quotient_terminal));
            const auto q_end = evaluate_public_selector(s, ends, terminal_point);
            const auto terminal_vanishing = edge_domain->zero_polynomial_eval(terminal_point);
            return terminal_vanishing * (terminal_quotient - terminal_vanishing * terminal_mask) ==
                   q_end * (terminal_state - target);
        }

        std::vector<FieldElement> node_multiplicities(const PublicStatement &s, bool source = false)
        {
            std::vector<FieldElement> multiplicity(s.node_domain_size, FieldElement::zero());
            for (const auto &edge : s.topology)
                multiplicity.at(static_cast<std::size_t>(source ? edge.src : edge.dst)) += FieldElement::one();
            return multiplicity;
        }

        std::vector<FieldElement> make_route_table_values(const PublicStatement &s, const std::vector<FieldElement> &targets,
                                                          const FieldElement &eta)
        {
            if (targets.size() != s.nodes)
                throw std::runtime_error("Shared Neighborhood node target shape mismatch");
            std::vector<FieldElement> table(s.node_domain_size, FieldElement::zero());
            for (std::size_t node = 0; node < s.nodes; ++node)
                table[node] = FieldElement(static_cast<std::uint64_t>(node)) + eta * targets[node];
            return table;
        }

        std::vector<FieldElement> make_route_query_values(const PublicStatement &s, const std::vector<FieldElement> &edge_targets,
                                                          const FieldElement &eta, bool source = false)
        {
            if (edge_targets.size() != s.edges)
                throw std::runtime_error("Shared Neighborhood edge target shape mismatch");
            std::vector<FieldElement> query(s.edge_domain_size, FieldElement::zero());
            for (std::size_t edge = 0; edge < s.edges; ++edge)
                query[edge] = FieldElement(source ? s.topology[edge].src : s.topology[edge].dst) + eta * edge_targets[edge];
            return query;
        }

        FieldElement evaluate_public_node_id(const PublicStatement &s, const FieldElement &point)
        {
            const auto domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            std::vector<FieldElement> ids(s.node_domain_size, FieldElement::zero());
            for (std::size_t i = 0; i < s.nodes; ++i)
                ids[i] = FieldElement(static_cast<std::uint64_t>(i));
            return Polynomial::from_evaluations("sn/public/node_id", std::move(ids), domain).evaluate(point);
        }

        FieldElement evaluate_public_edge_endpoint(const PublicStatement &s, const FieldElement &point, bool source)
        {
            const auto domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            std::vector<FieldElement> ids(s.edge_domain_size, FieldElement::zero());
            for (std::size_t i = 0; i < s.edges; ++i)
                ids[i] = FieldElement(source ? s.topology[i].src : s.topology[i].dst);
            return Polynomial::from_evaluations("sn/public/edge_endpoint", std::move(ids), domain).evaluate(point);
        }

        void absorb_recorded_commitment(ProofVerifyContext &context, const std::string &label)
        {
            const auto &record = required_commitment(context.proof, label);
            context.transcript.absorb_commitment(label, record.point);
            context.objects.emplace(label, Commitment{label, record.point, nullptr});
        }

        bool check_route_tuple(const ProofVerifyContext &context, const std::string &stem, const std::string &node_target_label,
                               const std::string &edge_target_label, const FieldElement &eta, const FieldElement &zeta, bool source = false)
        {
            const auto group = required_opening_group(context.proof, stem + "/zeta");
            const auto table = required_opening_value(group, stem + "/Table");
            const auto query = required_opening_value(group, stem + "/Query");
            const auto node_target = required_opening_value(group, node_target_label);
            const auto edge_target = required_opening_value(group, edge_target_label);
            return table == evaluate_public_node_id(context.statement, zeta) + eta * node_target &&
                   query == evaluate_public_edge_endpoint(context.statement, zeta, source) + eta * edge_target;
        }

        bool verify_linear_commitment_point(const MechanismProof &proof, const std::string &derived_label,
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

        struct ChannelWitness
        {
            std::string channel;
            std::string weight_label;
            std::vector<FieldElement> weights;
            std::string target_node_label;
            std::vector<FieldElement> targets;
        };

        void prove_bound_route(ProofBuildContext &context, const std::string &stem, const std::string &node_label,
                               const std::string &edge_label, const std::vector<FieldElement> &node_values,
                               const std::vector<FieldElement> &edge_values, const std::vector<FieldElement> &multiplicity,
                               bool source = false, const std::vector<std::string> &extra_openings = {})
        {
            const auto &s = context.statement;
            const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto eta = context.transcript.challenge_excluding(stem + "/eta", [](const FieldElement &value) { return value.is_zero(); });
            const auto table = make_route_table_values(s, node_values, eta);
            const auto query = make_route_query_values(s, edge_values, eta, source);
            const auto commit_tuple = [&](const std::string &label, const std::string &value_label,
                                          const std::vector<FieldElement> &values, const auto &domain)
            {
                auto polynomial = Polynomial::from_evaluations(label, values, domain);
                const auto &opening = context.objects.at(value_label).opening_polynomial;
                if (opening == nullptr || opening->zero_domain_blinder.size() != 8)
                    throw std::runtime_error("Shared Neighborhood route source lacks its rank-8 privacy mask");
                auto mask = opening->zero_domain_blinder;
                for (auto &coefficient : mask)
                    coefficient *= eta;
                polynomial.set_zero_domain_blinder(std::move(mask));
                commit_polynomial(context, label, std::move(polynomial));
            };
            commit_tuple(stem + "/Table", node_label, table, node_domain);
            commit_tuple(stem + "/Query", edge_label, query, edge_domain);
            std::vector<std::string> openings{node_label, edge_label};
            openings.insert(openings.end(), extra_openings.begin(), extra_openings.end());
            prove_route_argument(context, stem, table, query, multiplicity, s.nodes, s.edges, node_domain, edge_domain, openings);
        }

        void commit_channel_psq_and_route(ProofBuildContext &context, const ChannelWitness &channel,
                                          const std::vector<FieldElement> &starts, const std::vector<FieldElement> &ends,
                                          const std::vector<FieldElement> &multiplicity)
        {
            build_and_commit_psq(context, channel.channel, channel.weight_label, channel.weights, channel.targets, starts, ends);
            const auto targets = edge_target_values(context.statement, channel.targets);
            prove_bound_route(context, route_prefix(channel.channel), channel.target_node_label, target_edge_label(channel.channel),
                              channel.targets, targets, multiplicity);
            prove_shared_neighborhood_psq_openings(context, channel.channel, channel.weight_label);
        }

        struct MappingColumn
        {
            std::string label;
            std::vector<FieldElement> weights;
        };

        struct MappingColumns
        {
            struct Lookup
            {
                std::vector<std::pair<std::string, FieldElement>> node_terms, edge_terms;
                std::string node_inverse, edge_inverse;
            };
            std::vector<MappingColumn> node;
            std::vector<MappingColumn> edge;
            std::size_t source_relations = 0;
            std::vector<Lookup> lookups;
            FieldElement beta;
        };

        std::vector<MappingColumns::Lookup> source_lookups(const PublicStatement &s, const FieldElement &eta)
        {
            if (!uses_source_logup(s.variant))
                return {};
            const bool tuple = s.variant == Variant::IntegerTupleLogUp;
            std::vector<MappingColumns::Lookup> result(tuple ? 1 : s.width);
            for (std::size_t index = 0; index < result.size(); ++index)
            {
                auto &lookup = result[index];
                lookup.node_inverse = "sn/source_logup/inv_node/" + std::to_string(index);
                lookup.edge_inverse = "sn/source_logup/inv_edge/" + std::to_string(index);
                auto coefficient = eta;
                if (index == 0)
                {
                    lookup.node_terms.emplace_back(kSourceScore, coefficient);
                    lookup.edge_terms.emplace_back(kEdgeSourceScore, coefficient);
                    coefficient *= eta;
                }
                for (std::size_t lane = index; lane < (tuple ? s.width : index + 1); ++lane)
                {
                    lookup.node_terms.emplace_back(projection_label(lane), coefficient);
                    lookup.edge_terms.emplace_back(edge_projection_label(lane), coefficient);
                    coefficient *= eta;
                }
            }
            return result;
        }

        template <typename Context>
        auto prepare_source_lookups(Context &context)
        {
            const auto nonzero = [](const auto &value) { return value.is_zero(); };
            std::vector<MappingColumns::Lookup> lookups;
            auto beta = FieldElement::zero();
            if (!uses_source_logup(context.statement.variant))
                return std::pair{std::move(lookups), beta};
            lookups = source_lookups(context.statement, context.transcript.challenge_excluding("sn/source_logup/eta", nonzero));
            beta = context.transcript.challenge_excluding("sn/source_logup/beta", nonzero);
            const auto &s = context.statement;
            for (const auto &lookup : lookups)
            {
                if constexpr (std::is_same_v<Context, ProofBuildContext>)
                {
                    const auto inverse = [&](const std::string &label, const auto &terms, bool edge)
                    {
                        const auto active = edge ? s.edges : s.nodes;
                        const auto &name = edge ? s.edge_domain : s.node_domain;
                        const auto capacity = edge ? s.edge_domain_size : s.node_domain_size;
                        std::vector<FieldElement> values(active, FieldElement::zero());
                        for (std::size_t row = 0; row < active; ++row)
                            values[row] = beta - FieldElement(edge ? s.topology[row].src : row);
                        for (const auto &[column, coefficient] : terms)
                        {
                            const auto &source = context.objects.at(column).opening_polynomial->values();
                            for (std::size_t row = 0; row < active; ++row)
                                values[row] -= coefficient * source[row];
                        }
                        algebra::batch_invert_in_place(&values);
                        values.resize(capacity, FieldElement::zero());
                        commit_masked_evaluations(context, label, values, algebra::RootOfUnityDomain::create(name, capacity), 8);
                    };
                    inverse(lookup.node_inverse, lookup.node_terms, false);
                    inverse(lookup.edge_inverse, lookup.edge_terms, true);
                }
                else
                {
                    absorb_recorded_commitment(context, lookup.node_inverse);
                    absorb_recorded_commitment(context, lookup.edge_inverse);
                }
            }
            return std::pair{std::move(lookups), beta};
        }

        MappingColumns mapping_columns(const PublicStatement &s, const std::vector<ChannelWitness> &channels,
                                       const std::vector<FieldElement> &starts, const FieldElement &r, const FieldElement &chi,
                                       std::vector<MappingColumns::Lookup> lookups, const FieldElement &beta)
        {
            std::vector<protocol::FixedMappingRow> source_rows, target_starts;
            source_rows.reserve(s.edges);
            target_starts.reserve(s.nodes);
            for (std::size_t edge = 0; edge < s.edges; ++edge)
            {
                source_rows.push_back({edge, s.topology[edge].src});
                if (!starts[edge].is_zero())
                    target_starts.push_back({edge, s.topology[edge].dst});
            }
            require(target_starts.size() == s.nodes, "integer SN target segment starts do not cover every node");

            const bool unfolded = materializes_integer_edge_projection(s.variant);
            const auto projection_count = lookups.empty() ? (unfolded ? s.width : 1) : 0;
            const auto source_count = lookups.empty() ? projection_count + 1 : 0;
            std::vector<std::size_t> sizes;
            std::vector<protocol::FixedMapping> maps;
            for (std::size_t i = 0; i < source_count + channels.size(); ++i)
            {
                const auto node_index = sizes.size();
                sizes.insert(sizes.end(), {s.node_domain_size, s.edge_domain_size});
                maps.push_back({node_index + 1, node_index, i < source_count ? source_rows : target_starts});
            }
            auto weights = protocol::fixed_mapping_weights(sizes, maps, r, chi);
            MappingColumns result;
            result.source_relations = source_count + lookups.size();
            result.lookups = std::move(lookups);
            result.beta = beta;
            for (std::size_t i = 0; i < projection_count; ++i)
            {
                result.node.push_back({unfolded ? projection_label(i) : kPStar, std::move(weights[2 * i])});
                result.edge.push_back({unfolded ? edge_projection_label(i) : kPStarEdge, std::move(weights[2 * i + 1])});
            }
            if (result.lookups.empty())
            {
                result.node.push_back({kSourceScore, std::move(weights[2 * projection_count])});
                result.edge.push_back({kEdgeSourceScore, std::move(weights[2 * projection_count + 1])});
            }
            auto lookup_weight = FieldElement::one();
            for (std::size_t i = 0; i < channels.size(); ++i)
                lookup_weight *= chi;
            std::vector<std::uint64_t> counts(s.nodes, 0);
            for (const auto &edge : s.topology)
                ++counts.at(edge.src);
            for (const auto &lookup : result.lookups)
            {
                std::vector<FieldElement> node_weights(s.node_domain_size, FieldElement::zero());
                std::vector<FieldElement> edge_weights(s.edge_domain_size, FieldElement::zero());
                for (std::size_t node = 0; node < s.nodes; ++node)
                    node_weights[node] = lookup_weight * FieldElement(counts[node]);
                std::fill_n(edge_weights.begin(), s.edges, -lookup_weight);
                result.node.push_back({lookup.node_inverse, std::move(node_weights)});
                result.edge.push_back({lookup.edge_inverse, std::move(edge_weights)});
                lookup_weight *= chi;
            }
            for (std::size_t i = 0; i < channels.size(); ++i)
            {
                const auto index = 2 * (source_count + i);
                result.node.push_back({channels[i].target_node_label, std::move(weights[index])});
                result.edge.push_back({target_edge_label(channels[i].channel), std::move(weights[index + 1])});
            }
            return result;
        }

        std::vector<std::string> map_zeta_labels(const MappingColumns &columns)
        {
            std::vector<std::string> labels{kMapNode, kMapEdge, kMapNodeQuotient, quotient_mask_label(kMapNodeQuotient),
                                            kMapEdgeQuotient, quotient_mask_label(kMapEdgeQuotient), kU, kBStar,
                                            kProductQuotient, quotient_mask_label(kProductQuotient)};
            for (const auto &column : columns.node)
                labels.push_back(column.label);
            for (const auto &column : columns.edge)
                labels.push_back(column.label);
            if (columns.edge.front().label != kPStarEdge)
                labels.push_back(kPStarEdge);
            for (const auto &lookup : columns.lookups)
            {
                for (const auto &[name, _] : lookup.node_terms)
                    labels.push_back(name);
                for (const auto &[name, _] : lookup.edge_terms)
                    labels.push_back(name);
            }
            return labels;
        }

        std::vector<std::string> map_previous_labels(const MappingColumns &columns)
        {
            std::vector<std::string> labels;
            for (std::size_t i = columns.source_relations; i < columns.edge.size(); ++i)
                labels.push_back(columns.edge[i].label);
            return labels;
        }

        std::vector<std::string> map_padding_labels(const std::vector<MappingColumn> &columns, bool edge)
        {
            std::vector<std::string> labels;
            labels.reserve(columns.size() + (edge ? 2 : 0));
            for (const auto &column : columns)
                labels.push_back(column.label);
            if (edge)
                labels.insert(labels.end(), {kU, kBStar});
            return labels;
        }

        template <typename Context>
        FieldElement map_opening_point(Context &context, const algebra::RootOfUnityDomain &node_domain,
                                       const algebra::RootOfUnityDomain &edge_domain)
        {
            const auto zeta = context.transcript.challenge_excluding("sn/map/zeta", [&](const FieldElement &point)
            {
                return point.is_zero() || node_domain.zero_polynomial_eval(point).is_zero() ||
                       edge_domain.zero_polynomial_eval(point).is_zero();
            });
            const auto &vk = context.key.vk;
            for (const auto &point : {FieldElement::one(), zeta, zeta * node_domain.omega,
                                     zeta * edge_domain.omega, zeta * edge_domain.omega.inv()})
                require(!(crypto::g2_mul(vk.g2_one, point) == vk.g2_tau), "integer SN map opening point collides with the SRS trapdoor");
            return zeta;
        }

        void open_map_values(ProofBuildContext &context, const std::string &group, const std::vector<std::string> &labels,
                             const FieldElement &point)
        {
            std::vector<FieldElement> values;
            values.reserve(labels.size());
            for (const auto &label : labels)
                values.push_back(evaluate_opening(context, label, point));
            add_opening_group(context, group, labels, values, point);
        }

        MappingColumns begin_integer_mapping(ProofBuildContext &context, const std::vector<ChannelWitness> &channels,
                                             const std::vector<FieldElement> &starts)
        {
            const auto &s = context.statement;
            const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            auto [lookups, beta] = prepare_source_lookups(context);
            const auto r = context.transcript.challenge("sn/map/r");
            const auto nonzero = [](const FieldElement &value) { return value.is_zero(); };
            const auto chi = context.transcript.challenge_excluding("sn/map/chi", nonzero);
            auto columns = mapping_columns(s, channels, starts, r, chi, std::move(lookups), beta);
            const auto commit_state = [&](const char *label, const auto &domain, const std::vector<MappingColumn> &terms)
            {
                std::vector<FieldElement> contributions(domain->size, FieldElement::zero());
                for (const auto &term : terms)
                {
                    const auto &values = context.objects.at(term.label).opening_polynomial->values();
                    require(values.size() == contributions.size(), "integer SN mapping column has an unexpected native domain");
                    for (std::size_t row = 0; row < contributions.size(); ++row)
                        contributions[row] += term.weights[row] * values[row];
                }
                commit_masked_evaluations(context, label, protocol::build_reverse_sum(contributions), domain, 8);
            };
            commit_state(kMapNode, node_domain, columns.node);
            commit_state(kMapEdge, edge_domain, columns.edge);
            return columns;
        }

        void prove_integer_mapping(ProofBuildContext &context, const MappingColumns &columns, const std::vector<FieldElement> &starts)
        {
            const auto &s = context.statement;
            const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto coefficients = [&](const std::string &label) { return materialize(*context.objects.at(label).opening_polynomial); };
            const auto nonzero = [](const FieldElement &value) { return value.is_zero(); };
            const auto node_state = coefficients(kMapNode);
            const auto edge_state = coefficients(kMapEdge);
            auto endpoint_polynomial = Polynomial::from_coefficients(kMapEndpoint, add_poly(node_state, edge_state));
            require(endpoint_polynomial.evaluate(FieldElement::one()).is_zero(), "integer SN coordinate maps disagree at the common endpoint");
            context.objects.emplace(kMapEndpoint, Commitment{kMapEndpoint,
                crypto::g1_add(context.objects.at(kMapNode).point, context.objects.at(kMapEdge).point),
                std::make_shared<Polynomial>(std::move(endpoint_polynomial))});

            const auto alpha = context.transcript.challenge_excluding("sn/map/alpha", nonzero);
            const auto map_quotient = [&](const char *label, const auto &domain, const auto &state, const auto &terms, bool edge)
            {
                const Coefficients one{FieldElement::one()};
                std::vector<FieldElement> last(domain->size, FieldElement::zero());
                last.back() = FieldElement::one();
                const auto last_poly = materialize(selector_polynomial("sn/map/last", last, domain));
                Coefficients contribution;
                for (const auto &term : terms)
                    contribution = add_poly(contribution, mul_poly(coefficients(term.label),
                        materialize(selector_polynomial("sn/map/weight", term.weights, domain))));
                auto step = mul_poly(sub_poly(one, last_poly), sub_poly(sub_poly(state, rotate_poly(state, domain->omega)), contribution));
                for (auto &coefficient : step)
                    coefficient *= alpha;
                auto residual = add_poly(mul_poly(last_poly, state), step);
                std::vector<FieldElement> active(domain->size, FieldElement::zero());
                std::fill_n(active.begin(), edge ? s.edges : s.nodes, FieldElement::one());
                const auto valid = materialize(selector_polynomial("sn/map/valid", active, domain));
                auto power = alpha * alpha;
                if (edge)
                {
                    const auto start = materialize(selector_polynomial("sn/map/start", starts, domain));
                    const auto interior = mul_poly(valid, sub_poly(one, start));
                    for (const auto &target : map_previous_labels(columns))
                    {
                        const auto values = coefficients(target);
                        auto segment = mul_poly(interior, sub_poly(values, rotate_poly(values, domain->omega.inv())));
                        for (auto &coefficient : segment)
                            coefficient *= power;
                        residual = add_poly(residual, segment);
                        power *= alpha;
                    }
                }
                Coefficients padding;
                for (const auto &source : map_padding_labels(terms, edge))
                {
                    auto coefficients_to_pad = coefficients(source);
                    for (auto &coefficient : coefficients_to_pad)
                        coefficient *= power;
                    padding = add_poly(padding, coefficients_to_pad);
                    power *= alpha;
                }
                residual = add_poly(residual, mul_poly(sub_poly(one, valid), padding));
                if (!columns.lookups.empty())
                {
                    std::vector<FieldElement> ids(domain->size, FieldElement::zero());
                    for (std::size_t row = 0; row < (edge ? s.edges : s.nodes); ++row)
                        ids[row] = FieldElement(edge ? s.topology[row].src : row);
                    const auto denominator_base = sub_poly({columns.beta}, materialize(selector_polynomial("sn/map/source_id", ids, domain)));
                    for (const auto &lookup : columns.lookups)
                    {
                        auto denominator = denominator_base;
                        for (const auto &[name, scalar] : edge ? lookup.edge_terms : lookup.node_terms)
                        {
                            auto column = coefficients(name);
                            for (auto &value : column)
                                value *= scalar;
                            denominator = sub_poly(denominator, column);
                        }
                        auto inverse_residual = sub_poly(valid, mul_poly(denominator, coefficients(edge ? lookup.edge_inverse : lookup.node_inverse)));
                        for (auto &value : inverse_residual)
                            value *= power;
                        residual = add_poly(residual, inverse_residual);
                        power *= alpha;
                    }
                }
                return quotient_by_domain_vanishing(Polynomial::from_coefficients(label, std::move(residual)), domain->size, label);
            };
            commit_quotient_with_mask(context, kMapNodeQuotient,
                map_quotient(kMapNodeQuotient, node_domain, node_state, columns.node, false), node_domain->size);
            commit_quotient_with_mask(context, kMapEdgeQuotient,
                map_quotient(kMapEdgeQuotient, edge_domain, edge_state, columns.edge, true), edge_domain->size);
            auto product = sub_poly(coefficients(kBStar), mul_poly(coefficients(kU), coefficients(kPStarEdge)));
            commit_quotient_with_mask(context, kProductQuotient, quotient_by_domain_vanishing(
                Polynomial::from_coefficients(kProductQuotient, std::move(product)), edge_domain->size, kProductQuotient), edge_domain->size);

            const auto zeta = map_opening_point(context, *node_domain, *edge_domain);
            open_map_values(context, "sn/map/zeta", map_zeta_labels(columns), zeta);
            open_map_values(context, "sn/map/next_node", {kMapNode}, zeta * node_domain->omega);
            open_map_values(context, "sn/map/next_edge", {kMapEdge}, zeta * edge_domain->omega);
            open_map_values(context, "sn/map/previous_edge", map_previous_labels(columns), zeta * edge_domain->omega.inv());
            add_opening_group(context, "sn/map/at_one", {kMapEndpoint}, {FieldElement::zero()}, FieldElement::one());
        }

        MappingColumns begin_integer_mapping(ProofVerifyContext &context, const std::vector<ChannelWitness> &channels,
                                             const std::vector<FieldElement> &starts)
        {
            auto [lookups, beta] = prepare_source_lookups(context);
            const auto r = context.transcript.challenge("sn/map/r");
            const auto nonzero = [](const FieldElement &value) { return value.is_zero(); };
            const auto chi = context.transcript.challenge_excluding("sn/map/chi", nonzero);
            absorb_recorded_commitment(context, kMapNode);
            absorb_recorded_commitment(context, kMapEdge);
            return mapping_columns(context.statement, channels, starts, r, chi, std::move(lookups), beta);
        }

        bool verify_integer_mapping(ProofVerifyContext &context, const MappingColumns &columns, const std::vector<FieldElement> &starts)
        {
            const auto &s = context.statement;
            const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto nonzero = [](const FieldElement &value) { return value.is_zero(); };
            context.objects.emplace(kMapEndpoint, Commitment{kMapEndpoint,
                crypto::g1_add(context.objects.at(kMapNode).point, context.objects.at(kMapEdge).point), nullptr});
            const auto alpha = context.transcript.challenge_excluding("sn/map/alpha", nonzero);
            for (const auto *label : {kMapNodeQuotient, kMapEdgeQuotient, kProductQuotient})
            {
                absorb_recorded_commitment(context, label);
                absorb_recorded_commitment(context, quotient_mask_label(label));
            }

            const auto zeta = map_opening_point(context, *node_domain, *edge_domain);
            const auto previous_labels = map_previous_labels(columns);
            if (!verify_opening_group(context, "sn/map/zeta", map_zeta_labels(columns), zeta) ||
                !verify_opening_group(context, "sn/map/next_node", {kMapNode}, zeta * node_domain->omega) ||
                !verify_opening_group(context, "sn/map/next_edge", {kMapEdge}, zeta * edge_domain->omega) ||
                !verify_opening_group(context, "sn/map/previous_edge", previous_labels, zeta * edge_domain->omega.inv()) ||
                !verify_opening_group(context, "sn/map/at_one", {kMapEndpoint}, FieldElement::one()) ||
                !required_opening_value(required_opening_group(context.proof, "sn/map/at_one"), kMapEndpoint).is_zero())
                return false;
            const auto &group = required_opening_group(context.proof, "sn/map/zeta");
            const auto value = [&](const std::string &label) { return required_opening_value(group, label); };
            const auto raw_quotient = [&](const std::string &label, const algebra::RootOfUnityDomain &domain)
            {
                const auto vanishing = domain.zero_polynomial_eval(zeta);
                return vanishing * (value(label) - vanishing * value(quotient_mask_label(label)));
            };
            const auto residual = [&](const char *label, const char *next_group, const auto &domain, const auto &terms)
            {
                const auto interpolation = domain->barycentric_weights(zeta);
                auto contribution = FieldElement::zero();
                for (const auto &term : terms)
                    contribution += algebra::dot_product(interpolation, term.weights) * value(term.label);
                const auto next = required_opening_value(required_opening_group(context.proof, next_group), label);
                const auto identities = protocol::reverse_sum_residual(interpolation.back(), value(label), next, contribution);
                return identities.terminal + alpha * identities.step;
            };
            auto node_residual = residual(kMapNode, "sn/map/next_node", node_domain, columns.node);
            auto edge_residual = residual(kMapEdge, "sn/map/next_edge", edge_domain, columns.edge);
            const auto valid = evaluate_public_selector(s, valid_edge_selector(s), zeta);
            std::vector<FieldElement> active_nodes(s.node_domain_size, FieldElement::zero());
            std::fill_n(active_nodes.begin(), s.nodes, FieldElement::one());
            const auto valid_node = selector_polynomial("sn/map/valid", active_nodes, node_domain).evaluate(zeta);
            const auto start = evaluate_public_selector(s, starts, zeta);
            const auto &previous = required_opening_group(context.proof, "sn/map/previous_edge");
            auto power = alpha * alpha;
            for (const auto &target : previous_labels)
            {
                edge_residual += power * protocol::target_segment_residual(valid, start, value(target), required_opening_value(previous, target));
                power *= alpha;
            }
            for (const auto &source : map_padding_labels(columns.edge, true))
            {
                edge_residual += power * (FieldElement::one() - valid) * value(source);
                power *= alpha;
            }
            const auto edge_id = columns.lookups.empty() ? FieldElement::zero() : evaluate_public_edge_endpoint(s, zeta, true);
            const auto node_id = columns.lookups.empty() ? FieldElement::zero() : evaluate_public_node_id(s, zeta);
            const auto lookup_residual = [&](const auto &lookup, bool edge)
            {
                auto denominator = columns.beta - (edge ? edge_id : node_id);
                for (const auto &[name, coefficient] : edge ? lookup.edge_terms : lookup.node_terms)
                    denominator -= coefficient * value(name);
                return (edge ? valid : valid_node) - denominator * value(edge ? lookup.edge_inverse : lookup.node_inverse);
            };
            for (const auto &lookup : columns.lookups)
            {
                edge_residual += power * lookup_residual(lookup, true);
                power *= alpha;
            }
            power = alpha * alpha;
            for (const auto &source : map_padding_labels(columns.node, false))
            {
                node_residual += power * (FieldElement::one() - valid_node) * value(source);
                power *= alpha;
            }
            for (const auto &lookup : columns.lookups)
            {
                node_residual += power * lookup_residual(lookup, false);
                power *= alpha;
            }
            return node_residual == raw_quotient(kMapNodeQuotient, *node_domain) &&
                   edge_residual == raw_quotient(kMapEdgeQuotient, *edge_domain) &&
                   value(kBStar) - value(kU) * value(kPStarEdge) == raw_quotient(kProductQuotient, *edge_domain);
        }

        void absorb_psq_commitments(ProofVerifyContext &context, const std::string &channel)
        {
            const auto psq = psq_labels(channel);
            if (!context.objects.contains(psq.target_edge))
                absorb_recorded_commitment(context, psq.target_edge);
            absorb_recorded_commitment(context, psq.state);
            absorb_recorded_commitment(context, psq.quotient_step);
            absorb_recorded_commitment(context, quotient_mask_label(psq.quotient_step));
            absorb_recorded_commitment(context, psq.quotient_terminal);
            absorb_recorded_commitment(context, quotient_mask_label(psq.quotient_terminal));
        }

        bool verify_channel_psq_and_route(ProofVerifyContext &context, const ChannelWitness &channel,
                                         const std::vector<FieldElement> &multiplicity)
        {
            const auto &s = context.statement;
            const auto node_domain = algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size);
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            absorb_psq_commitments(context, channel.channel);
            const auto eta = context.transcript.challenge_excluding(route_prefix(channel.channel) + "/eta",
                                                                    [](const FieldElement &value) { return value.is_zero(); });
            absorb_recorded_commitment(context, route_prefix(channel.channel) + "/Table");
            absorb_recorded_commitment(context, route_prefix(channel.channel) + "/Query");
            FieldElement zeta = FieldElement::zero();
            if (!verify_route_argument(context, route_prefix(channel.channel), multiplicity, s.nodes, s.edges, node_domain, edge_domain,
                                       {channel.target_node_label, target_edge_label(channel.channel)}, &zeta))
                return false;
            if (!check_route_tuple(context, route_prefix(channel.channel), channel.target_node_label, target_edge_label(channel.channel), eta, zeta))
                return false;
            return verify_shared_neighborhood_psq_openings(context, channel.channel, channel.weight_label);
        }
    }

    void prove_shared_neighborhood_psq_openings(ProofBuildContext &context, const std::string &channel,
                                                const std::string &weight_label)
    {
        prove_psq_openings(context, channel, weight_label);
    }

    bool verify_shared_neighborhood_psq_openings(ProofVerifyContext &context, const std::string &channel,
                                                  const std::string &weight_label)
    {
        return verify_psq_openings(context, channel, weight_label);
    }

    std::string integer_operand_commitments_digest(const PublicStatement &statement, const MechanismProof &proof)
    {
        auto material = std::string("zkGAT integer numerator operands v2");
        material += sha256_hex(statement.canonical_json());
        for (const auto &label : source_commitment_labels(statement))
        {
            material += label;
            material.push_back('\0');
            const auto point = crypto::serialize(required_commitment(proof, label).point);
            material.append(reinterpret_cast<const char *>(point.data()), point.size());
        }
        return sha256_hex(material);
    }

    std::vector<std::string> shared_neighborhood_commitment_labels(const PublicStatement &s)
    {
        validate_topology(s);
        auto labels = shared_base_commitment_labels(s);
        const bool integer = uses_integer_numerator(s.variant);
        if (integer)
        {
            labels.insert(labels.end(), {target_edge_label("den"), target_edge_label("agg")});
            for (const auto &lookup : source_lookups(s, FieldElement::one()))
                labels.insert(labels.end(), {lookup.node_inverse, lookup.edge_inverse});
            labels.insert(labels.end(), {kMapNode, kMapEdge});
            if (uses_shared_neighborhood(s.variant))
                labels.insert(labels.end(), {kW, target_edge_label("shared")});
        }
        for (const auto &channel : channels(s))
        {
            const auto psq = psq_prefix(channel);
            if (!integer)
                labels.push_back(target_edge_label(channel));
            labels.push_back(psq + "/state");
            labels.push_back(psq + "/Q_step");
            labels.push_back(quotient_mask_label(psq + "/Q_step"));
            labels.push_back(psq + "/Q_group_terminal");
            labels.push_back(quotient_mask_label(psq + "/Q_group_terminal"));
            if (!integer)
            {
                const auto route = route_labels(route_prefix(channel));
                labels.insert(labels.end(), route.begin(), route.end());
            }
        }
        if (integer)
            labels.insert(labels.end(), {kMapNodeQuotient, quotient_mask_label(kMapNodeQuotient),
                                         kMapEdgeQuotient, quotient_mask_label(kMapEdgeQuotient), kProductQuotient, quotient_mask_label(kProductQuotient)});
        return labels;
    }

    std::vector<std::string> shared_neighborhood_opening_group_labels(const PublicStatement &s)
    {
        validate_topology(s);
        std::vector<std::string> labels;
        const bool integer = uses_integer_numerator(s.variant);
        if (integer)
            labels = {"sn/map/zeta", "sn/map/next_node", "sn/map/next_edge", "sn/map/previous_edge", "sn/map/at_one"};
        for (const auto &channel : channels(s))
        {
            if (!integer)
            {
                const auto route = route_opening_group_labels(route_prefix(channel));
                labels.insert(labels.end(), route.begin(), route.end());
            }
            labels.push_back(psq_prefix(channel) + "/open/step");
            labels.push_back(psq_prefix(channel) + "/open/step_next");
            labels.push_back(psq_prefix(channel) + "/open/group_terminal");
        }
        return labels;
    }

    void prove_shared_neighborhood(ProofBuildContext &context)
    {
        const auto &s = context.statement;
        validate_topology(s);
        const bool integer = uses_integer_numerator(s.variant);
        const bool unfolded = materializes_integer_edge_projection(s.variant);
        if (integer)
            commit_integer_neighborhood_operands(context);
        else
            commit_raw_witness(context, make_raw_witness(context));

        if (unfolded)
        {
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            const auto &witness = context.real_input->witness;
            for (std::size_t lane = 0; lane < s.width; ++lane)
            {
                std::vector<FieldElement> column(s.edge_domain_size, FieldElement::zero());
                for (std::size_t edge = 0; edge < s.edges; ++edge)
                    column[edge] = witness.h_prime[s.topology[edge].src][lane];
                commit_masked_evaluations(context, edge_projection_label(lane), column, edge_domain, 8);
            }
        }
        const auto xi = context.transcript.challenge_excluding("sn/width_fold_xi", [](const FieldElement &x) { return x.is_zero(); });
        const auto node_label = integer ? kJStar : kHaggStar;
        const auto weight_label = integer ? kBStar : kVStar;
        const auto first_fold = unfolded ? kPStarEdge : (integer ? kPStar : kVStar);
        std::vector<std::pair<std::string, FieldElement>> first_terms, target_terms;
        auto xi_power = FieldElement::one();
        for (std::size_t lane = 0; lane < s.width; ++lane)
        {
            first_terms.emplace_back(unfolded ? edge_projection_label(lane) : (integer ? projection_label(lane) : v_label(lane)), xi_power);
            target_terms.emplace_back(integer ? numerator_label(lane) : hagg_label(lane), xi_power);
            xi_power *= xi;
        }
        derive_linear_commitment(context, first_fold, first_terms);
        derive_linear_commitment(context, node_label, target_terms);
        require_linear_mask_lineage(context, first_fold, first_terms);
        require_linear_mask_lineage(context, node_label, target_terms);

        const auto active_values = [&](const std::string &label, std::size_t count)
        {
            const auto &values = context.objects.at(label).opening_polynomial->values();
            return std::vector<FieldElement>(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count));
        };
        const auto u = active_values(kU, s.edges);
        const auto denominator = active_values(kSum, s.nodes);
        const auto folded_targets = active_values(node_label, s.nodes);
        const auto starts = group_start_selector(s);
        const auto ends = group_end_selector(s, starts);
        MappingColumns mapping;
        std::vector<FieldElement> folded_edges;
        if (integer)
        {
            const auto edge_domain = algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size);
            std::vector<FieldElement> edge_projection;
            if (unfolded)
                edge_projection = active_values(kPStarEdge, s.edges);
            else
            {
                const auto node_projection = active_values(kPStar, s.nodes);
                edge_projection.resize(s.edges);
                for (std::size_t edge = 0; edge < s.edges; ++edge)
                    edge_projection[edge] = node_projection[s.topology[edge].src];
                commit_masked_evaluations(context, kPStarEdge, pad_to_domain(edge_projection, s.edge_domain_size), edge_domain, 8);
            }
            folded_edges.resize(s.edges);
            for (std::size_t edge = 0; edge < s.edges; ++edge)
                folded_edges[edge] = u[edge] * edge_projection[edge];
            commit_masked_evaluations(context, kBStar, pad_to_domain(folded_edges, s.edge_domain_size), edge_domain, 8);
            const auto &witness = context.real_input->witness;
            std::vector<FieldElement> edge_scores(s.edge_domain_size, FieldElement::zero());
            for (std::size_t edge = 0; edge < s.edges; ++edge)
                edge_scores[edge] = witness.e_src[s.topology[edge].src];
            commit_masked_evaluations(context, kEdgeSourceScore, edge_scores, edge_domain, 8);
            const std::vector<ChannelWitness> fixed_targets{{"den", {}, {}, kSum, denominator}, {"agg", {}, {}, kJStar, folded_targets}};
            for (const auto &target : fixed_targets)
                commit_masked_evaluations(context, target_edge_label(target.channel),
                    pad_to_domain(edge_target_values(s, target.targets), s.edge_domain_size), edge_domain, 8);
            mapping = begin_integer_mapping(context, fixed_targets, starts);
        }
        else
            folded_edges = active_values(kVStar, s.edges);

        std::vector<ChannelWitness> route_channels;
        if (uses_shared_neighborhood(s.variant))
        {
            const auto lambda = context.transcript.challenge_excluding("sn/shared_lambda", [](const FieldElement &x) { return x.is_zero(); });
            const std::vector<std::pair<std::string, FieldElement>> weight_terms{{kU, FieldElement::one()}, {weight_label, lambda}};
            derive_linear_commitment(context, kW, weight_terms);
            require_linear_mask_lineage(context, kW, weight_terms);
            if (integer)
            {
                const std::vector<std::pair<std::string, FieldElement>> edge_terms{
                    {target_edge_label("den"), FieldElement::one()}, {target_edge_label("agg"), lambda}};
                derive_linear_commitment(context, target_edge_label("shared"), edge_terms);
                require_linear_mask_lineage(context, target_edge_label("shared"), edge_terms);
                route_channels.push_back(ChannelWitness{"shared", kW, active_values(kW, s.edges), {}, {}});
            }
            else
            {
                const std::vector<std::pair<std::string, FieldElement>> sum_terms{{kSum, FieldElement::one()}, {node_label, lambda}};
                derive_linear_commitment(context, kT, sum_terms);
                require_linear_mask_lineage(context, kT, sum_terms);
                route_channels.push_back(ChannelWitness{"shared", kW, active_values(kW, s.edges), kT, active_values(kT, s.nodes)});
            }
        }
        else
        {
            route_channels.push_back(ChannelWitness{"den", kU, u, kSum, denominator});
            route_channels.push_back(ChannelWitness{"agg", weight_label, std::move(folded_edges), node_label, folded_targets});
        }

        if (integer)
        {
            for (const auto &channel : route_channels)
                build_and_commit_psq(context, channel.channel, channel.weight_label, channel.weights, channel.targets, starts, ends);
            prove_integer_mapping(context, mapping, starts);
            for (const auto &channel : route_channels)
                prove_shared_neighborhood_psq_openings(context, channel.channel, channel.weight_label);
        }
        else
        {
            const auto multiplicity = node_multiplicities(s);
            for (const auto &channel : route_channels)
                commit_channel_psq_and_route(context, channel, starts, ends, multiplicity);
        }
    }

    bool verify_shared_neighborhood(ProofVerifyContext &context)
    {
        const auto &s = context.statement;
        validate_topology(s);
        const bool integer = uses_integer_numerator(s.variant);
        const bool unfolded = materializes_integer_edge_projection(s.variant);
        for (const auto &label : source_commitment_labels(s))
            absorb_recorded_commitment(context, label);
        if (unfolded)
            for (std::size_t lane = 0; lane < s.width; ++lane)
                absorb_recorded_commitment(context, edge_projection_label(lane));

        const auto xi = context.transcript.challenge_excluding("sn/width_fold_xi", [](const FieldElement &x) { return x.is_zero(); });
        const auto node_label = integer ? kJStar : kHaggStar;
        const auto weight_label = integer ? kBStar : kVStar;
        const auto first_fold = unfolded ? kPStarEdge : (integer ? kPStar : kVStar);
        auto xi_power = FieldElement::one();
        std::vector<std::pair<std::string, FieldElement>> first_terms, target_terms;
        for (std::size_t lane = 0; lane < s.width; ++lane)
        {
            first_terms.emplace_back(unfolded ? edge_projection_label(lane) : (integer ? projection_label(lane) : v_label(lane)), xi_power);
            target_terms.emplace_back(integer ? numerator_label(lane) : hagg_label(lane), xi_power);
            xi_power *= xi;
        }
        if (!verify_linear_commitment_point(context.proof, first_fold, first_terms) ||
            !verify_linear_commitment_point(context.proof, node_label, target_terms))
            return false;
        absorb_recorded_commitment(context, first_fold);
        absorb_recorded_commitment(context, node_label);
        const auto starts = group_start_selector(s);
        MappingColumns mapping;
        if (integer)
        {
            if (!unfolded)
                absorb_recorded_commitment(context, kPStarEdge);
            absorb_recorded_commitment(context, kBStar);
            absorb_recorded_commitment(context, kEdgeSourceScore);
            absorb_recorded_commitment(context, target_edge_label("den"));
            absorb_recorded_commitment(context, target_edge_label("agg"));
            const std::vector<ChannelWitness> fixed_targets{{"den", {}, {}, kSum, {}}, {"agg", {}, {}, kJStar, {}}};
            mapping = begin_integer_mapping(context, fixed_targets, starts);
        }

        std::vector<ChannelWitness> route_channels;
        if (uses_shared_neighborhood(s.variant))
        {
            const auto lambda = context.transcript.challenge_excluding("sn/shared_lambda", [](const FieldElement &x) { return x.is_zero(); });
            if (!verify_linear_commitment_point(context.proof, kW, {{kU, FieldElement::one()}, {weight_label, lambda}}))
                return false;
            absorb_recorded_commitment(context, kW);
            if (integer)
            {
                if (!verify_linear_commitment_point(context.proof, target_edge_label("shared"),
                        {{target_edge_label("den"), FieldElement::one()}, {target_edge_label("agg"), lambda}}))
                    return false;
                absorb_recorded_commitment(context, target_edge_label("shared"));
            }
            else
            {
                if (!verify_linear_commitment_point(context.proof, kT, {{kSum, FieldElement::one()}, {node_label, lambda}}))
                    return false;
                absorb_recorded_commitment(context, kT);
            }
            route_channels.push_back(ChannelWitness{"shared", kW, {}, kT, {}});
        }
        else
        {
            route_channels.push_back(ChannelWitness{"den", kU, {}, kSum, {}});
            route_channels.push_back(ChannelWitness{"agg", weight_label, {}, node_label, {}});
        }

        if (integer)
        {
            for (const auto &channel : route_channels)
                absorb_psq_commitments(context, channel.channel);
            if (!verify_integer_mapping(context, mapping, starts))
                return false;
            for (const auto &channel : route_channels)
                if (!verify_shared_neighborhood_psq_openings(context, channel.channel, channel.weight_label))
                    return false;
        }
        else
        {
            const auto multiplicity = node_multiplicities(s);
            for (const auto &channel : route_channels)
                if (!verify_channel_psq_and_route(context, channel, multiplicity))
                    return false;
        }
        return true;
    }
}
