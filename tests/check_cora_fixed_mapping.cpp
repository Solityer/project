#include "data/loader.hpp"
#include "protocol/weighted_sum.hpp"

#include <array>
#include <bit>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace
{
    using gatzk::algebra::FieldElement;

    void require(bool condition, const char *message)
    {
        if (!condition)
            throw std::runtime_error(message);
    }

    std::vector<FieldElement> combine(std::span<const FieldElement> values, std::span<const FieldElement> weights)
    {
        require(values.size() < weights.size(), "test column has no reserved row");
        std::vector<FieldElement> contributions(weights.size(), FieldElement::zero());
        for (std::size_t i = 0; i < values.size(); ++i)
            contributions[i] = values[i] * weights[i];
        return contributions;
    }
}

int main(int argc, char **argv)
{
    try
    {
        require(argc == 2, "usage: check_cora_fixed_mapping configs/cora_secure.cfg");
        const auto config = gatzk::util::load_config(argv[1]);
        const auto graph = gatzk::data::normalize_graph_input(gatzk::data::load_dataset(config), config);
        require(graph.num_nodes == 2708 && graph.edges.size() == 13264 && graph.graph_count == 1, "expected complete registered Cora graph");
        const auto nodes = graph.num_nodes;
        const auto edges = graph.edges.size();
        const auto zero = FieldElement::zero();
        const auto one = FieldElement::one();
        std::vector<FieldElement> source_values(nodes), edge_source(edges), edge_target(edges);
        for (std::size_t node = 0; node < nodes; ++node)
            source_values[node] = graph.features[node][0];

        using namespace gatzk::protocol;
        std::vector<FixedMappingRow> source_rows, target_starts;
        source_rows.reserve(edges);
        target_starts.reserve(nodes);
        std::size_t interior = edges;
        for (std::size_t edge = 0; edge < edges; ++edge)
        {
            const auto &topology = graph.edges[edge];
            const bool first = edge == 0 || graph.edges[edge - 1].dst != topology.dst;
            source_rows.push_back({edge, topology.src});
            if (first)
                target_starts.push_back({edge, topology.dst});
            else if (interior == edges)
                interior = edge;
            edge_source[edge] = source_values[topology.src];
            edge_target[edge] = source_values[topology.dst];
            const auto previous = edge == 0 ? zero : edge_target[edge - 1];
            require(target_segment_residual(one, first ? one : zero, edge_target[edge], previous).is_zero(),
                    "valid target segment failed its recurrence");
        }
        require(target_starts.size() == nodes && interior != edges, "expected Cora target segment structure");
        const auto wrong_segment = edge_target[interior] + one;
        require(!target_segment_residual(one, zero, wrong_segment, edge_target[interior - 1]).is_zero(),
                "changed interior edge passed the segment recurrence");

        const std::array capacities{std::bit_ceil(nodes + 1), std::bit_ceil(edges + 1), std::bit_ceil(edges + 1)};
        const std::array mappings{FixedMapping{1, 0, source_rows}, FixedMapping{2, 0, target_starts}};
        const auto weights = fixed_mapping_weights(capacities, mappings, FieldElement(11), FieldElement(19));
        const auto node_contributions = combine(source_values, weights[0]);
        const auto source_contributions = combine(edge_source, weights[1]);
        const auto target_contributions = combine(edge_target, weights[2]);
        auto edge_contributions = source_contributions;
        for (std::size_t i = 0; i < target_contributions.size(); ++i)
            edge_contributions[i] += target_contributions[i];
        const auto node_state = build_reverse_sum(node_contributions);
        const auto edge_state = build_reverse_sum(edge_contributions);
        require((node_state.front() + edge_state.front()).is_zero(), "valid coordinate maps failed the common endpoint");
        for (std::size_t row = 0; row < edge_state.size(); ++row)
        {
            const bool last = row + 1 == edge_state.size();
            const auto residual = reverse_sum_residual(last ? one : zero, edge_state[row], edge_state[last ? 0 : row + 1], edge_contributions[row]);
            require(residual.terminal.is_zero() && residual.step.is_zero(), "valid reverse state failed a row constraint");
        }
        const auto forged_end = reverse_sum_residual(one, one, edge_state.front(), zero);
        require(!forged_end.terminal.is_zero(), "forged terminal passed reverse-sum constraints");

        edge_contributions[interior] += weights[1][interior];
        const auto wrong_state = build_reverse_sum(edge_contributions);
        require(!(node_state.front() + wrong_state.front()).is_zero(), "changed source edge passed the common endpoint");
        std::cout << "Cora fixed mapping and terminal arithmetic passed for " << nodes << " nodes and " << edges << " edges\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
