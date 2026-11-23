#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "gatzk/mechanism/internal.hpp"

namespace gatzk::supplementary
{
    enum class Experiment
    {
        Lookup,
        Neighborhood,
    };

    enum class Scheme
    {
        DirectLookup,
        MultiColumnLookup,
        FeatureFolding,
        IndependentVerification,
        IndependentBatchedKzg,
        SharedNeighborhood,
    };

    struct RunOptions
    {
        Experiment experiment = Experiment::Lookup;
        Scheme scheme = Scheme::DirectLookup;
        std::string dataset_id;
        std::filesystem::path real_input_path;
        std::filesystem::path real_input_metadata_path;
        std::filesystem::path score_source_path;
        std::filesystem::path srs_path;
        std::filesystem::path witness_seed_file;
        std::string backend = "cpu";
        int device = -1;
        std::filesystem::path proof_out;
        std::filesystem::path statement_out;
        std::filesystem::path receipt_out;
    };

    struct ScoreSourceOptions
    {
        std::string dataset_id;
        std::filesystem::path config_path;
        std::filesystem::path real_input_path;
        std::filesystem::path real_input_metadata_path;
        std::filesystem::path output_path;
        std::filesystem::path receipt_out;
    };

    struct VerifyOptions
    {
        std::filesystem::path proof_path;
        std::filesystem::path statement_path;
        std::filesystem::path srs_path;
        std::filesystem::path receipt_out;
    };

    struct VerifyBatchOptions
    {
        std::filesystem::path manifest_path;
    };

    struct ProtocolState
    {
        mechanism::PublicStatement statement;
        mechanism::MechanismProof proof;
        crypto::KZGKeyPair key;
        std::vector<std::uint8_t> witness_seed;
        mechanism::internal::RealMechanismInput real_input;
        crypto::Transcript transcript{"zkgat-supplementary-uninitialized"};
        double commitment_time_ms = 0.0;
        std::map<std::string, crypto::Commitment> objects;
        std::string scheme_id;
        std::string statement_sha256;
    };

    struct SupplementaryOpeningGroup
    {
        std::string label;
        std::vector<std::string> members;
        std::uint64_t fold_degree = 0;
    };

    struct Exp2Profile
    {
        std::size_t route_count = 0;
        std::size_t tuple_width = 0;
        std::size_t source_commitment_count = 0;
        std::size_t auxiliary_commitment_count = 0;
        std::size_t edge_feature_witnesses_per_edge = 0;
        std::size_t edge_score_witnesses_per_edge = 1;
        std::uint64_t eta_compression_numerator = 0;
        std::uint64_t tuple_identity_numerator = 0;
        std::uint64_t logup_denominator_numerator = 0;
        std::uint64_t quotient_identity_numerator = 0;
        std::uint64_t terminal_crpc_numerator = 0;
        std::uint64_t opening_fold_numerator = 0;
        std::uint64_t width_fold_numerator = 0;
        std::uint64_t quotient_crs_numerator = 0;
        std::uint64_t field_unamplified_numerator = 0;
        std::uint64_t fiat_shamir_query_budget_max = 0;
        std::uint64_t total_128bit_assumption_terms = 0;
        std::uint64_t kzg_point_group_games = 0;
        std::uint64_t registry_assumption_terms = 1;
        std::uint64_t random_oracle_assumption_terms = 1;
        std::uint64_t field_bound_bits = 254;
        std::uint64_t computational_assumption_bits = 128;
        std::uint64_t required_kzg_assumption_bits = 128;
        std::uint64_t required_fiat_shamir_assumption_bits = 128;
        std::uint64_t target_security_bits = 120;
        std::uint64_t max_field_identity_degree = 0;
        std::uint64_t max_field_excluded_roots = 0;
        std::string scalar_modulus_decimal;
        std::string field_denominator_decimal;
        std::string crs_denominator_decimal;
        std::string field_error_numerator_decimal;
        std::string crs_error_numerator_decimal;
        std::string total_error_numerator_decimal;
        std::string target_error_numerator_decimal;
        bool meets_target = false;
        std::vector<std::string> challenge_labels;
        std::vector<SupplementaryOpeningGroup> opening_groups;
    };

    std::string to_string(Experiment value);
    std::string to_string(Scheme value);
    Experiment parse_experiment(const std::string &value);
    Scheme parse_scheme(const std::string &value);

    void run_prove(const RunOptions &options);
    void run_verify(const VerifyOptions &options);
    void run_verify_batch(const VerifyBatchOptions &options);
    void run_prepare_score_source(const ScoreSourceOptions &options);

    void prove_exp2(mechanism::internal::ProofBuildContext &context, Scheme scheme);
    bool verify_exp2(mechanism::internal::ProofVerifyContext &context, Scheme scheme);
    std::vector<std::string> exp2_commitment_labels(const mechanism::PublicStatement &statement, Scheme scheme);
    std::vector<std::string> exp2_opening_group_labels(const mechanism::PublicStatement &statement, Scheme scheme);
    Exp2Profile exp2_profile(const mechanism::PublicStatement &statement, Scheme scheme);
    void prove_exp3(mechanism::internal::ProofBuildContext &context, Scheme scheme);
    bool verify_exp3(mechanism::internal::ProofVerifyContext &context, Scheme scheme);
}
