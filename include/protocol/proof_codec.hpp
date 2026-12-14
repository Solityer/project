#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "protocol/proof.hpp"

namespace gatzk::protocol
{
    inline constexpr std::size_t kProofScalarBytes = 32;

    std::vector<std::uint8_t> serialize_proof(const Proof &proof);
    Proof parse_proof(const VerifierContext &context, const std::vector<std::uint8_t> &bytes);
}
