#pragma once

#include <functional>
#include <span>
#include <string_view>

#include "crypto/kzg.hpp"
#include "protocol/weighted_sum.hpp"

namespace gatzk::protocol
{
    struct CrpcLayout
    {
        std::size_t rows;
        std::size_t inner;
        std::size_t columns;
        bool public_left;
        std::size_t left_tail;
        std::size_t right_tail;
        std::size_t output_tail;
        std::size_t correction_tail;

        std::size_t semantic_length() const;
        std::size_t correction_length() const;
        std::size_t coefficient_capacity() const;
    };

    struct CrpcCoefficient
    {
        std::vector<algebra::FieldElement> semantic;
        std::vector<algebra::FieldElement> tail;
    };

    struct CrpcWitness
    {
        CrpcLayout layout;
        std::vector<CrpcCoefficient> left;
        std::vector<CrpcCoefficient> right;
        CrpcCoefficient output;
        // C13 order: private f_t, g_t, c, Qhat, r_Q. Public f_t are reconstructed.
        std::vector<crypto::Commitment> commitments;
    };

    enum class CrpcSource { Left, Right, Output, Tail };

    // Ordinary coordinates are (matrix row, matrix column); tail coordinates are
    // (coefficient commitment index, index within its independently masked tail).
    using CrpcBasisContribution = std::function<void(CrpcSource, std::size_t, std::size_t, const algebra::FieldElement &)>;

    struct CrpcBasisSources
    {
        std::span<const crypto::Commitment> left;
        std::span<const crypto::Commitment> right;
        std::span<const crypto::Commitment> output;
        std::span<const crypto::Commitment> tail_blocks;
    };

    struct CrpcBasisSourceDomains
    {
        std::span<const std::string> left;
        std::span<const std::string> right;
        std::span<const std::string> output;
        std::string_view tail_domain;
        std::size_t tail_domain_size;
    };

    using CrpcBasisColumnEvaluation = std::function<algebra::FieldElement(CrpcSource, std::size_t)>;

    CrpcWitness commit_crpc(const CrpcLayout &layout, std::string_view label, std::span<const algebra::FieldElement> left,
                            std::span<const algebra::FieldElement> right, std::span<const algebra::FieldElement> output,
                            const crypto::KZGKeyPair &key);

    // Concatenate tails in basis commitment order; block at domain size minus one.
    std::vector<crypto::Commitment> commit_crpc_tail_views(const CrpcWitness &witness, const std::shared_ptr<algebra::RootOfUnityDomain> &domain,
                                                           std::size_t mask_length, const std::string &label, const crypto::KZGKeyPair &key);

    // These are the actual masked values for the C13 opening registry.
    std::vector<algebra::FieldElement> evaluate_crpc(const CrpcWitness &witness, const algebra::FieldElement &gamma);
    bool verify_crpc_identity(const CrpcLayout &layout, const algebra::FieldElement &gamma,
                              std::span<const algebra::FieldElement> claims, std::span<const algebra::FieldElement> public_left = {});

    void crpc_basis_contributions(const CrpcLayout &layout, const algebra::FieldElement &gamma, const algebra::FieldElement &chi,
                                  const CrpcBasisContribution &contribute);
    std::vector<std::vector<algebra::FieldElement>> crpc_basis_tail_weights(const CrpcLayout &layout, const algebra::FieldElement &gamma,
                                                                          const algebra::FieldElement &chi, std::size_t block_capacity);
    std::vector<crypto::Commitment> commit_crpc_basis_states(const CrpcLayout &layout, const CrpcBasisSources &sources,
                                                             const algebra::FieldElement &gamma, const algebra::FieldElement &chi,
                                                             std::size_t mask_length, const std::string &label, const crypto::KZGKeyPair &key);

    ReverseSumResidual evaluate_crpc_basis_residual(const CrpcLayout &layout, const CrpcBasisSourceDomains &domains,
                                                   const algebra::RootOfUnityDomain &domain, const algebra::FieldElement &gamma,
                                                   const algebra::FieldElement &chi, const algebra::FieldElement &point,
                                                   const algebra::FieldElement &state, const algebra::FieldElement &next_state,
                                                   const CrpcBasisColumnEvaluation &source_at_point);
    // B8c opens this single commitment to zero at one. The verifier derives the same point without witnesses.
    crypto::Commitment crpc_basis_endpoint(std::span<const crypto::Commitment> states, const algebra::FieldElement &basis_value,
                                          const crypto::G1Point &generator, const std::string &label, bool prover_material);

    // Combine only coefficient objects for B8b; the correction and its mask are C13-only.
    crypto::Commitment crpc_basis_commitment(const CrpcLayout &layout, std::span<const crypto::Commitment> commitments,
                                            const algebra::FieldElement &chi, const std::string &label);
    crypto::Commitment crpc_basis_polynomial(const CrpcWitness &witness, const algebra::FieldElement &chi, const std::string &label);

    // Materialize the K1 combination with one dense buffer, even for strided inputs.
    // Its public constituent value list must already have been absorbed before rho.
    crypto::Commitment fold_crpc_opening(const CrpcWitness &witness, const algebra::FieldElement &rho, const std::string &label);
    crypto::Commitment fold_crpc_commitments(std::span<const crypto::Commitment> commitments, const algebra::FieldElement &rho, const std::string &label);

    bool verify_crpc_opening(const CrpcLayout &layout, const std::vector<crypto::Commitment> &commitments, const algebra::FieldElement &gamma,
                             const std::vector<algebra::FieldElement> &claims, const algebra::FieldElement &rho,
                             const crypto::G1Point &opening, const crypto::KZGVerifierKey &key,
                             std::span<const algebra::FieldElement> public_left = {});
}
