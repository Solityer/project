#pragma once

#include "protocol/common.hpp"

namespace gatzk::supplementary
{
    struct InventoryGroup
    {
        std::string label;
        std::vector<std::string> members;
        // Either a Fiat-Shamir challenge label or a documented point derivation
        // from one (for example, "derive:<challenge>*omega_edge").
        std::string point_challenge;
        std::string fold_challenge;
        std::size_t fold_degree = 0;
    };

    struct InventoryDescriptor
    {
        std::string scheme_id;
        std::vector<std::string> commitments;
        std::vector<InventoryGroup> openings;
        std::size_t fold_degree_sum = 0;
    };

    InventoryDescriptor exp3_inventory(Scheme scheme);
    std::vector<std::string> exp3_security_budget_challenge_labels(Scheme scheme);
}
