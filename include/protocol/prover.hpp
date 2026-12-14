#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "algebra/domain_evaluation.hpp"
#include "protocol/proof.hpp"
#include "protocol/verifier_context.hpp"

namespace gatzk::protocol
{

    std::vector<algebra::FieldElement> evaluate_spilled_evaluation_polynomial_points(const TraceArtifacts::SpilledEvaluationPolynomial &spilled,
                                                                                     const std::shared_ptr<algebra::RootOfUnityDomain> &domain,
                                                                                     const std::vector<algebra::FieldElement> &points,
                                                                                     const std::vector<const algebra::DomainEvaluationWeights *> &weights);

    algebra::FieldElement evaluate_spilled_evaluation_polynomial(const TraceArtifacts::SpilledEvaluationPolynomial &spilled,
                                                                 const std::shared_ptr<algebra::RootOfUnityDomain> &domain, const algebra::FieldElement &point,
                                                                 const algebra::DomainEvaluationWeights &weights);

    struct SpilledEvaluationRequest
    {
        const TraceArtifacts::SpilledEvaluationPolynomial *spilled = nullptr;
        std::shared_ptr<algebra::RootOfUnityDomain> domain;
        std::vector<algebra::FieldElement> points;
        std::vector<const algebra::DomainEvaluationWeights *> weights;
    };

    std::vector<std::vector<algebra::FieldElement>> evaluate_spilled_evaluation_requests(const std::vector<SpilledEvaluationRequest> &requests,
                                                                                         std::size_t max_workers = 4);

    struct SrsCapacityPlan
    {
        std::map<std::string, std::size_t> domains;
        std::size_t degree_bound;
        std::size_t nodes;
        std::size_t edges;
        std::size_t components;
    };

    SrsCapacityPlan plan_srs_capacity(const util::AppConfig &config);
    struct IntegerForwardCheck;
    IntegerForwardCheck check_integer_forward(const util::AppConfig &config);
    ProtocolContext build_context(const util::AppConfig &config, RunMetrics *metrics = nullptr, bool retain_static_context_for_reuse = true);

    Proof prove(const ProtocolContext &context, const TraceArtifacts &trace, RunMetrics *metrics = nullptr);

    void export_run_artifacts(const ProtocolContext &context, const TraceArtifacts &trace, const Proof &proof,
                              const std::vector<std::uint8_t> &proof_bytes, const VerifierContext &verifier_context, const Proof &parsed_proof,
                              RunMetrics metrics, bool verifier_accepted, bool final_accepted);

}
