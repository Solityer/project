#include "protocol/exp3_inventory.hpp"

#include "gatzk/mechanism/internal.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gatzk::supplementary
{
    namespace
    {
        using mechanism::Mechanism;
        using mechanism::PublicStatement;
        using mechanism::Variant;

        struct ChannelNames
        {
            std::string name;
            std::string weight;
            std::string target;
        };

        std::vector<ChannelNames> channels(Scheme scheme)
        {
            if (scheme == Scheme::SharedNeighborhood)
                return {{"shared", "sn/w_edge", "sn/T_node"}};
            if (scheme == Scheme::IndependentVerification || scheme == Scheme::IndependentBatchedKzg)
                return {{"den", "sn/U_edge", "sn/Sum_node"}, {"agg", "sn/V_star_edge", "sn/Hagg_star_node"}};
            throw std::invalid_argument("EXP3 inventory requested for a non-EXP3 scheme");
        }

        std::string route_prefix(const std::string &channel)
        {
            return "sn/route/" + channel;
        }

        std::string psq_prefix(const std::string &channel)
        {
            return "sn/psq/" + channel;
        }

        std::string target_edge(const std::string &channel)
        {
            return "sn/target_edge/" + channel;
        }

        std::string mask_label(const std::string &quotient)
        {
            return mechanism::internal::quotient_mask_label(quotient);
        }

        std::string scheme_id(Scheme scheme)
        {
            switch (scheme)
            {
            case Scheme::IndependentVerification:
                return "exp3.independent_verification.v1";
            case Scheme::IndependentBatchedKzg:
                return "exp3.independent_batched_kzg.current_step_only.v1";
            case Scheme::SharedNeighborhood:
                return "exp3.shared_neighborhood.v1";
            default:
                throw std::invalid_argument("EXP3 inventory requested for a non-EXP3 scheme");
            }
        }

        PublicStatement inventory_statement(Scheme scheme)
        {
            PublicStatement s;
            s.mechanism = Mechanism::SharedNeighborhood;
            s.variant = scheme == Scheme::SharedNeighborhood ? Variant::Original : Variant::Control;
            s.width = 8;
            s.nodes = 1;
            s.edges = 1;
            s.graphs = 1;
            s.node_domain = "N";
            s.edge_domain = "edge";
            s.node_domain_size = 2;
            s.edge_domain_size = 2;
            s.node_ptr = {0, 1};
            s.edge_ptr = {0, 1};
            s.topology = {{0, 0, 0}};
            return s;
        }

        std::vector<std::string> route_current_members(const std::string &stem, const ChannelNames &channel)
        {
            return {stem + "/Table",
                    stem + "/Query",
                    stem + "/J_node",
                    stem + "/J_edge",
                    stem + "/R_node",
                    stem + "/R_edge",
                    stem + "/Q_inv_node",
                    mask_label(stem + "/Q_inv_node"),
                    stem + "/Q_inv_edge",
                    mask_label(stem + "/Q_inv_edge"),
                    stem + "/Q_acc_node",
                    mask_label(stem + "/Q_acc_node"),
                    stem + "/Q_acc_edge",
                    mask_label(stem + "/Q_acc_edge"),
                    channel.target,
                    target_edge(channel.name)};
        }

        std::vector<InventoryGroup> route_groups(const ChannelNames &channel)
        {
            const auto stem = route_prefix(channel.name);
            const auto zeta = stem + "/zeta";
            const auto terminal_y = stem + "/terminal_y";
            const auto point = [&](const std::string &group)
            {
                return "mechanism_open_fold:v3:" + group;
            };
            return {
                {zeta, route_current_members(stem, channel), zeta, point(zeta), 15},
                {stem + "/zeta_next_node", {stem + "/R_node"}, "derive:" + zeta + "*omega_N",
                 point(stem + "/zeta_next_node"), 0},
                {stem + "/zeta_next_edge", {stem + "/R_edge"}, "derive:" + zeta + "*omega_edge",
                 point(stem + "/zeta_next_edge"), 0},
                {stem + "/terminal_shifted", {stem + "/R_edge_shifted"}, terminal_y,
                 point(stem + "/terminal_shifted"), 0},
                {stem + "/terminal_edge", {stem + "/R_edge"}, "derive:" + terminal_y + "+delta_edge_minus_node",
                 point(stem + "/terminal_edge"), 0},
                {stem + "/terminal_fixed", {stem + "/terminal_virtual"}, "public:N:point_at(nodes)",
                 point(stem + "/terminal_fixed"), 0},
            };
        }

        std::vector<InventoryGroup> psq_groups(const ChannelNames &channel)
        {
            const auto prefix = psq_prefix(channel.name);
            const auto state = prefix + "/state";
            const auto q_step = prefix + "/Q_step";
            const auto q_terminal = prefix + "/Q_group_terminal";
            const auto zeta = prefix + "/zeta";
            const auto step = prefix + "/open/step";
            const auto next = prefix + "/open/step_next";
            const auto terminal = prefix + "/open/group_terminal";
            const auto fold = [](const std::string &label) { return "mechanism_open_fold:v3:" + label; };
            return {
                {step, {state, channel.weight, q_step, mask_label(q_step)}, zeta, fold(step), 3},
                {next, {state, channel.weight}, "derive:" + zeta + "*omega_edge", fold(next), 1},
                {terminal, {state, target_edge(channel.name), q_terminal, mask_label(q_terminal)},
                 prefix + "/terminal_point", fold(terminal), 3},
            };
        }

        void append(std::vector<InventoryGroup> &to, std::vector<InventoryGroup> from)
        {
            to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
        }

        std::vector<std::string> route_challenges(const ChannelNames &channel)
        {
            const auto stem = route_prefix(channel.name);
            std::vector<std::string> out{stem + "/eta", stem + "/beta", stem + "/zeta"};
            const auto groups = route_groups(channel);
            for (std::size_t i = 0; i < 3; ++i)
                out.push_back(groups[i].fold_challenge);
            out.push_back(stem + "/terminal_y");
            for (std::size_t i = 3; i < groups.size(); ++i)
                out.push_back(groups[i].fold_challenge);
            return out;
        }

        std::vector<std::string> native_psq_challenges(const ChannelNames &channel)
        {
            const auto prefix = psq_prefix(channel.name);
            const auto groups = psq_groups(channel);
            return {prefix + "/zeta", groups[0].fold_challenge, groups[1].fold_challenge,
                    prefix + "/terminal_point", groups[2].fold_challenge};
        }

        void validate_descriptor(const InventoryDescriptor &d)
        {
            std::vector<std::string> seen_commitments;
            for (const auto &label : d.commitments)
            {
                if (label.empty() || std::find(seen_commitments.begin(), seen_commitments.end(), label) != seen_commitments.end())
                    throw std::logic_error("EXP3 inventory has an empty or duplicate commitment label");
                seen_commitments.push_back(label);
            }
            std::vector<std::string> seen_groups;
            std::size_t sum = 0;
            for (const auto &group : d.openings)
            {
                if (group.label.empty() || group.point_challenge.empty() || group.fold_challenge.empty() ||
                    group.members.empty() || group.members.size() != group.fold_degree + 1 ||
                    std::find(seen_groups.begin(), seen_groups.end(), group.label) != seen_groups.end())
                    throw std::logic_error("EXP3 inventory has an invalid, empty, or duplicate opening group");
                seen_groups.push_back(group.label);
                std::vector<std::string> seen_members;
                for (const auto &member : group.members)
                {
                    if (std::find(d.commitments.begin(), d.commitments.end(), member) == d.commitments.end() ||
                        std::find(seen_members.begin(), seen_members.end(), member) != seen_members.end())
                        throw std::logic_error("EXP3 inventory opening references an unknown or duplicate commitment");
                    seen_members.push_back(member);
                }
                sum += group.fold_degree;
            }
            if (sum != d.fold_degree_sum)
                throw std::logic_error("EXP3 inventory fold-degree sum disagrees with its groups");
        }
    }

    InventoryDescriptor exp3_inventory(Scheme scheme)
    {
        const auto statement = inventory_statement(scheme);
        InventoryDescriptor result;
        result.scheme_id = scheme_id(scheme);
        result.commitments = mechanism::internal::shared_neighborhood_commitment_labels(statement);

        const auto selected_channels = channels(scheme);
        if (scheme == Scheme::IndependentVerification || scheme == Scheme::SharedNeighborhood)
        {
            for (const auto &channel : selected_channels)
            {
                append(result.openings, route_groups(channel));
                append(result.openings, psq_groups(channel));
            }
        }
        else
        {
            for (const auto &channel : selected_channels)
                append(result.openings, route_groups(channel));

            const auto den = psq_prefix("den");
            const auto agg = psq_prefix("agg");
            const std::string batch_label = "sn/psq/independent_batched/open/step";
            const auto batch_fold = "mechanism_open_fold:v3:" + batch_label;
            const auto den_q = den + "/Q_step";
            const auto agg_q = agg + "/Q_step";
            result.openings.push_back({batch_label,
                                       {den + "/state", "sn/U_edge", den_q, mask_label(den_q),
                                        agg + "/state", "sn/V_star_edge", agg_q, mask_label(agg_q)},
                                       "sn/psq/independent_batched/zeta", batch_fold, 7});

            for (const auto &channel : selected_channels)
            {
                auto groups = psq_groups(channel);
                result.openings.push_back(std::move(groups[1]));
                result.openings.push_back(std::move(groups[2]));
            }
        }

        for (const auto &group : result.openings)
            result.fold_degree_sum += group.fold_degree;

        const auto native_groups = mechanism::internal::shared_neighborhood_opening_group_labels(statement);
        if (scheme != Scheme::IndependentBatchedKzg)
        {
            if (result.openings.size() != native_groups.size())
                throw std::logic_error("EXP3 native inventory does not match stock opening group count");
            for (std::size_t i = 0; i < native_groups.size(); ++i)
                if (result.openings[i].label != native_groups[i])
                    throw std::logic_error("EXP3 native inventory order differs from stock opening labels");
        }

        const auto expected_commitments = scheme == Scheme::SharedNeighborhood ? 44U : 64U;
        const auto expected_groups = scheme == Scheme::IndependentBatchedKzg ? 17U :
                                     scheme == Scheme::IndependentVerification ? 18U : 9U;
        const auto expected_fold_degree = scheme == Scheme::SharedNeighborhood ? 22U :
                                          scheme == Scheme::IndependentVerification ? 44U : 45U;
        if (result.commitments.size() != expected_commitments || result.openings.size() != expected_groups ||
            result.fold_degree_sum != expected_fold_degree)
            throw std::logic_error("EXP3 native inventory count or fold-degree budget mismatch");
        validate_descriptor(result);
        return result;
    }

    std::vector<std::string> exp3_security_budget_challenge_labels(Scheme scheme)
    {
        const auto selected_channels = channels(scheme);
        std::vector<std::string> challenges{"sn/width_fold_xi"};
        if (scheme == Scheme::SharedNeighborhood)
            challenges.push_back("sn/shared_lambda");

        if (scheme == Scheme::IndependentBatchedKzg)
        {
            for (const auto &channel : selected_channels)
            {
                auto channel_challenges = route_challenges(channel);
                challenges.insert(challenges.end(), channel_challenges.begin(), channel_challenges.end());
            }
            challenges.push_back("sn/psq/independent_batched/zeta");
            const auto inventory = exp3_inventory(scheme);
            const auto batch = std::find_if(inventory.openings.begin(), inventory.openings.end(), [](const auto &group)
                                            { return group.label == "sn/psq/independent_batched/open/step"; });
            challenges.push_back(batch->fold_challenge);
            for (const auto &channel : selected_channels)
            {
                const auto prefix = psq_prefix(channel.name);
                const auto groups = psq_groups(channel);
                challenges.push_back(groups[1].fold_challenge);
                challenges.push_back(prefix + "/terminal_point");
                challenges.push_back(groups[2].fold_challenge);
            }
            return challenges;
        }

        for (const auto &channel : selected_channels)
        {
            auto route = route_challenges(channel);
            challenges.insert(challenges.end(), route.begin(), route.end());
            auto psq = native_psq_challenges(channel);
            challenges.insert(challenges.end(), psq.begin(), psq.end());
        }
        return challenges;
    }
}
