#pragma once

#include "protocol/common.hpp"

namespace gatzk::supplementary
{
    void prove_exp3(mechanism::internal::ProofBuildContext &context, Scheme scheme);
    bool verify_exp3(mechanism::internal::ProofVerifyContext &context, Scheme scheme);
}
