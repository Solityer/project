#include "protocol/schema.hpp"

#include "protocol/challenges.hpp"
#include "protocol/proof.hpp"
#include "protocol/quotients.hpp"

#include <algorithm>
#include <set>
#include <sstream>
#include <stdexcept>
#include <array>
#include <functional>
#include <limits>
#include <numeric>
#include <tuple>
#include <memory>
#include <openssl/bn.h>

namespace gatzk::protocol
{
    std::string hidden_head_prefix(std::size_t layer_index, std::size_t local_head_index)
    {
        return "P_h_l" + std::to_string(layer_index) + "_h" + std::to_string(local_head_index);
    }

    std::string hidden_layer_concat_label(std::size_t layer_index) { return "P_H_cat_l" + std::to_string(layer_index); }

    std::string hidden_layer_concat_star_label(std::size_t layer_index) { return "P_H_cat_star_l" + std::to_string(layer_index); }

    std::string hidden_layer_cat_prefix(std::size_t layer_index) { return "P_cat_l" + std::to_string(layer_index); }

    std::string hidden_weight_label(std::size_t layer_index, std::size_t local_head_index)
    {
        return "V_h_l" + std::to_string(layer_index) + "_h" + std::to_string(local_head_index) + "_W";
    }

    std::string hidden_weight_column_label(std::size_t layer_index, std::size_t local_head_index, std::size_t column_index)
    {
        return hidden_weight_label(layer_index, local_head_index) + "_col" + std::to_string(column_index);
    }

    std::string hidden_src_label(std::size_t layer_index, std::size_t local_head_index)
    {
        return "V_h_l" + std::to_string(layer_index) + "_h" + std::to_string(local_head_index) + "_a_src";
    }

    std::string hidden_dst_label(std::size_t layer_index, std::size_t local_head_index)
    {
        return "V_h_l" + std::to_string(layer_index) + "_h" + std::to_string(local_head_index) + "_a_dst";
    }

    std::string hidden_challenge_name(std::string_view base, std::size_t layer_index, std::size_t local_head_index)
    {
        return std::string(base) + "_l" + std::to_string(layer_index) + "_h" + std::to_string(local_head_index);
    }

    std::string hidden_q_in_selector_label(std::size_t layer_index) { return "P_Q_in_valid_l" + std::to_string(layer_index); }

    std::string hidden_q_d_h_selector_label(std::size_t layer_index) { return "P_Q_d_h_valid_l" + std::to_string(layer_index); }

    std::string hidden_q_cat_selector_label(std::size_t layer_index) { return "P_Q_cat_valid_l" + std::to_string(layer_index); }

    std::string hidden_q_nd_h_selector_label(std::size_t layer_index) { return "P_Q_Nd_h_valid_l" + std::to_string(layer_index); }

    std::string output_q_cat_selector_label() { return "P_Q_cat_valid_out"; }

    std::string output_head_prefix(std::size_t head_index) { return "P_out" + std::to_string(head_index); }

    std::string output_y_lin_label(std::size_t head_index) { return "P_Y_lin_o" + std::to_string(head_index); }

    std::string output_y_label(std::size_t head_index) { return "P_Y_o" + std::to_string(head_index); }

    std::string canonical_matrix_column_label(const std::string &matrix_object, std::size_t column_index)
    {
        return matrix_object + "_CanCol" + std::to_string(column_index);
    }

    std::vector<std::string> CrpcRelationSpec::coefficient_commitments() const
    {
        std::vector<std::string> labels;
        if (!layout.public_left)
            for (std::size_t column = 0; column < layout.inner; ++column)
                labels.push_back(label + "/f/" + std::to_string(column));
        for (std::size_t row = 0; row < layout.inner; ++row)
            labels.push_back(label + "/g/" + std::to_string(row));
        labels.push_back(label + "/c");
        labels.push_back(label + "/Q");
        labels.push_back(label + "/r_Q");
        return labels;
    }

    std::vector<std::string> CrpcRelationSpec::tail_commitments(std::size_t domain_size) const
    {
        const auto values = static_cast<unsigned __int128>(layout.inner) *
                                (static_cast<unsigned __int128>(layout.left_tail) + layout.right_tail) + layout.output_tail;
        if (domain_size < 2 || values == 0 || values > std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("CRPC tail layout is outside the registered edge domain capacity");
        const auto blocks = static_cast<std::size_t>((values - 1) / (domain_size - 1) + 1);
        std::vector<std::string> labels;
        labels.reserve(blocks);
        for (std::size_t block = 0; block < blocks; ++block)
            labels.push_back(label + "/tail/" + std::to_string(block));
        return labels;
    }

    std::vector<std::string> CrpcRelationSpec::basis_domains() const
    {
        std::set<std::string> domains{right_domain, output_domain, tail_domain};
        if (!layout.public_left)
            domains.insert(left_domain);
        return {domains.begin(), domains.end()};
    }

    std::vector<CrpcRelationSpec> integer_crpc_relations(const ProtocolContext &context)
    {
        const auto rows = context.local.num_nodes;
        const auto &node_domain = context.domains.n->name;
        const auto &tail_domain = context.domains.edge->name;
        std::vector<CrpcRelationSpec> relations;
        const auto columns = [](const std::string &matrix, std::size_t count)
        {
            std::vector<std::string> labels;
            labels.reserve(count);
            for (std::size_t column = 0; column < count; ++column)
                labels.push_back(canonical_matrix_column_label(matrix, column));
            return labels;
        };
        const auto append_head = [&](const std::string &head, const std::string &input, const std::string &projection,
                                     std::size_t input_width, std::size_t width, const std::string &weights_domain,
                                     const std::string &scores_domain, std::vector<std::string> weights,
                                     const std::string &source_weights, const std::string &target_weights)
        {
            // Each private coefficient polynomial has a separate C13 opening and one B8 evaluation contribution.
            constexpr std::size_t coefficient_tail = 3;
            const auto prefix = head + "/CRPC/";
            const auto projection_columns = columns(projection, width);
            const bool public_input = input.empty();
            relations.push_back(CrpcRelationSpec{
                prefix + "projection", {rows, input_width, width, public_input, public_input ? 0 : coefficient_tail,
                                          coefficient_tail, coefficient_tail, coefficient_tail},
                public_input ? std::vector<std::string>{} : columns(input, input_width), std::move(weights), projection_columns,
                node_domain, weights_domain, node_domain, tail_domain});
            relations.push_back(CrpcRelationSpec{
                prefix + "source_score", {rows, width, 1, false, coefficient_tail, coefficient_tail, coefficient_tail, coefficient_tail},
                projection_columns, {model_proof_local_label(source_weights)}, {head + "_E_src"},
                node_domain, scores_domain, node_domain, tail_domain});
            relations.push_back(CrpcRelationSpec{
                prefix + "target_score", {rows, width, 1, false, coefficient_tail, coefficient_tail, coefficient_tail, coefficient_tail},
                projection_columns, {model_proof_local_label(target_weights)}, {head + "_E_dst"},
                node_domain, scores_domain, node_domain, tail_domain});
        };
        for (std::size_t layer = 0; layer < context.model.hidden_layers.size(); ++layer)
        {
            const auto &hidden = context.model.hidden_layers[layer];
            for (std::size_t head = 0; head < hidden.heads.size(); ++head)
            {
                const auto prefix = hidden_head_prefix(layer, head);
                const auto width = hidden.shape.head_dim;
                std::vector<std::string> weights;
                weights.reserve(width);
                for (std::size_t column = 0; column < width; ++column)
                    weights.push_back(model_proof_local_label(hidden_weight_column_label(layer, head, column)));
                append_head(prefix, layer == 0 ? std::string{} : hidden_layer_concat_label(layer - 1), prefix + "_H_prime",
                            hidden.input_dim, width, context.domains.in->name, context.domains.d->name, std::move(weights),
                            hidden_src_label(layer, head), hidden_dst_label(layer, head));
            }
        }
        for (std::size_t head = 0; head < context.model.output_layer.heads.size(); ++head)
        {
            const auto prefix = output_head_prefix(head);
            const auto width = context.local.num_classes;
            std::vector<std::string> weights;
            weights.reserve(width);
            for (std::size_t column = 0; column < width; ++column)
                weights.push_back(model_proof_local_label(output_weight_column_label(head, column)));
            append_head(prefix, hidden_layer_concat_label(context.model.hidden_layers.size() - 1), prefix + "_Y_prime",
                        context.model.output_layer.input_dim, width, context.domains.cat->name, context.domains.c->name, std::move(weights),
                        output_src_label(head), output_dst_label(head));
        }
        return relations;
    }

    std::string hidden_aggregation_binding_label(std::size_t layer_index, std::size_t local_head_index, std::string_view suffix)
    {
        return hidden_head_prefix(layer_index, local_head_index) + "_AggBind_" + std::string(suffix);
    }

    std::string output_aggregation_binding_label(std::size_t head_index, std::string_view suffix)
    {
        return output_head_prefix(head_index) + "_AggBind_" + std::string(suffix);
    }

    std::string output_weight_label(std::size_t head_index) { return "V_out" + std::to_string(head_index) + "_W"; }

    std::string output_weight_column_label(std::size_t head_index, std::size_t column_index)
    {
        return output_weight_label(head_index) + "_col" + std::to_string(column_index);
    }

    std::string output_src_label(std::size_t head_index) { return "V_out" + std::to_string(head_index) + "_a_src"; }

    std::string output_dst_label(std::size_t head_index) { return "V_out" + std::to_string(head_index) + "_a_dst"; }

    std::string output_bias_label(std::size_t head_index) { return "V_o" + std::to_string(head_index) + "_b"; }

    std::string output_challenge_name(std::string_view base, std::size_t head_index) { return std::string(base) + "_o" + std::to_string(head_index); }

    std::string hidden_model_binding_blinder_label(std::size_t layer_index, std::size_t local_head_index, std::string_view role)
    {
        return hidden_head_prefix(layer_index, local_head_index) + "_ModelBind_" + std::string(role) + "_R";
    }

    std::string output_model_binding_blinder_label(std::size_t head_index, std::string_view role)
    {
        return output_head_prefix(head_index) + "_ModelBind_" + std::string(role) + "_R";
    }

    std::string hidden_score_mask_label(std::size_t layer_index, std::size_t local_head_index, std::string_view role)
    {
        return hidden_head_prefix(layer_index, local_head_index) + "_ScoreMask_" + std::string(role);
    }

    std::string output_score_mask_label(std::size_t head_index, std::string_view role)
    {
        return output_head_prefix(head_index) + "_ScoreMask_" + std::string(role);
    }

    std::string hidden_score_mask_eval_name(std::size_t layer_index, std::size_t local_head_index, std::string_view role)
    {
        return "rho_h_l" + std::to_string(layer_index) + "_h" + std::to_string(local_head_index) + "_" + std::string(role);
    }

    std::string output_score_mask_eval_name(std::size_t head_index, std::string_view role)
    {
        return "rho_out" + std::to_string(head_index) + "_" + std::string(role);
    }

    std::string external_mask_label(std::string_view source_label) { return std::string(source_label) + "_ExternalMask"; }

    std::string external_mask_eval_name(std::string_view source_eval_name) { return std::string(source_eval_name) + "_mask"; }

    std::string model_proof_local_label(std::string_view vk_model_anchor_label) { return std::string(vk_model_anchor_label) + "_proof"; }

    std::string model_reblind_witness_label(std::string_view vk_model_anchor_label) { return std::string(vk_model_anchor_label) + "_S_model"; }

    std::string output_bias_view_prefix(std::size_t head_index) { return output_head_prefix(head_index) + "_BiasView_"; }

    std::string output_bias_view_label(std::size_t head_index, std::string_view suffix) { return output_bias_view_prefix(head_index) + std::string(suffix); }

    std::string output_bias_view_eta_label(std::size_t head_index) { return "eta_view:output-bias:" + std::to_string(head_index); }

    std::string output_bias_view_beta_label(std::size_t head_index) { return "beta_view:output-bias:" + std::to_string(head_index); }

    std::string output_bias_view_relation_challenge_label(std::size_t head_index) { return "y_rel:output-bias-terminal:" + std::to_string(head_index); }

    std::string output_bias_basis_prefix(std::size_t head_index) { return output_head_prefix(head_index) + "_BiasBasis_"; }

    std::string output_bias_basis_label(std::size_t head_index, std::string_view suffix) { return output_bias_basis_prefix(head_index) + std::string(suffix); }

    std::string output_bias_basis_chunk_label(std::size_t head_index, std::size_t chunk_index)
    {
        return output_bias_basis_prefix(head_index) + "Chunk_" + std::to_string(chunk_index);
    }

    std::string output_bias_basis_chunk_accumulator_label(std::size_t head_index, std::size_t chunk_index)
    {
        return output_bias_basis_chunk_label(head_index, chunk_index) + "_Acc";
    }

    std::string output_bias_basis_chunk_shifted_accumulator_label(std::size_t head_index, std::size_t chunk_index)
    {
        return output_bias_basis_chunk_label(head_index, chunk_index) + "_Acc_shifted";
    }

    std::string output_bias_basis_region_selector_label(std::size_t head_index, std::size_t chunk_index, std::string_view region)
    {
        return output_bias_basis_prefix(head_index) + "Q_" + std::string(region) + "_" + std::to_string(chunk_index);
    }

    std::string output_bias_basis_gamma_label(std::size_t head_index) { return "gamma_basis:output-bias:" + std::to_string(head_index); }

    std::string output_bias_basis_relation_challenge_label(std::size_t head_index)
    {
        return "y_rel:coefficient-basis:output-bias:" + std::to_string(head_index);
    }

    std::size_t signed_division_limb_count(std::size_t range_bits)
    {
        if (range_bits == 0 || range_bits >= 64)
        {
            throw std::runtime_error("SignedRoundDiv range_bits must be in [1,63]");
        }
        return (64U + range_bits - 1U) / range_bits;
    }

    std::string signed_division_limb_label(std::string_view division_prefix, std::string_view value_name, std::size_t limb_index)
    {
        return std::string(division_prefix) + "Limb_" + std::string(value_name) + "_" + std::to_string(limb_index);
    }

    std::string signed_division_range_label(std::string_view division_prefix, std::string_view value_name, std::size_t limb_index, std::string_view column_name)
    {
        return std::string(division_prefix) + "Range_" + std::string(value_name) + "_" + std::to_string(limb_index) + "_" + std::string(column_name);
    }

    std::string signed_division_beta_name(std::string_view division_prefix, std::string_view value_name, std::size_t limb_index)
    {
        std::string prefix(division_prefix);
        if (!prefix.empty() && prefix.back() == '_')
            prefix.pop_back();
        return "beta_div_range:" + prefix + ":" + std::string(value_name) + ":" + std::to_string(limb_index);
    }

    std::string output_external_eval_name(std::string_view base, std::size_t head_index)
    {
        return "mu_out" + std::to_string(head_index) + "_" + std::string(base);
    }

    std::string hidden_concat_xi_name(std::size_t layer_index) { return "xi_cat_l" + std::to_string(layer_index); }

    std::string hidden_concat_y_name(std::size_t layer_index) { return "y_cat_l" + std::to_string(layer_index); }

}
