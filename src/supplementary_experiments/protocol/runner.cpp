#include "protocol/common.hpp"

#include "protocol/exp3_inventory.hpp"
#include "gatzk/algebra/vector_ops.hpp"
#include "gatzk/data/loader.hpp"
#include "gatzk/model/gat.hpp"
#include "gatzk/protocol/schema.hpp"
#include "gatzk/protocol/trace.hpp"
#include "gatzk/util/config.hpp"
#include "mechanism/codec.hpp"
#include "mechanism/real_input.hpp"
#include "gatzk/util/route2.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <functional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#if GATZK_ENABLE_CUDA_BACKEND
#include <cuda_runtime_api.h>
#endif

namespace gatzk::supplementary
{
    namespace
    {
        using Clock = std::chrono::steady_clock;
        using Field = algebra::FieldElement;
        using mechanism::Edge;
        using mechanism::Mechanism;
        using mechanism::MechanismProof;
        using mechanism::PublicStatement;
        using mechanism::Variant;
        using mechanism::internal::RealMechanismInput;

        constexpr std::size_t kMaxStatementBytes = 1U << 30U;
        constexpr std::size_t kMaxProofBytes = 1U << 30U;
        constexpr std::uint64_t kFiatShamirQueryBudgetMax = 1U << 20U;
        constexpr std::string_view kStatementMagic = "zkgat_supplementary_statement_envelope_v1";
        constexpr std::array<std::uint8_t, 8> kProofMagic{'G', 'Z', 'K', 'S', 'U', 'P', 'P', '1'};

        struct Inventory
        {
            std::string scheme_id;
            std::vector<std::string> commitments;
            std::vector<InventoryGroup> openings;
            std::vector<std::string> challenge_labels;
            std::uint64_t fold_degree_sum = 0;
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
            std::uint64_t width_fold_numerator = 0;
            std::uint64_t quotient_crs_numerator = 0;
        };

        struct Envelope
        {
            Experiment experiment = Experiment::Lookup;
            Scheme scheme = Scheme::DirectLookup;
            std::string scheme_id;
            std::string source_relation_sha256;
            std::string source_score_sha256;
            std::string native_statement_sha256;
            std::string inventory_sha256;
            std::string security_budget_sha256;
            std::string inventory_json;
            std::string security_budget_json;
            std::string native_statement_json;
            std::string bytes;
            std::string canonical_score_source_path;
            std::string canonical_score_source_sha256;
            PublicStatement statement;
            std::string statement_sha256;
            Inventory inventory;
        };

        std::string supplementary_relation_sha256(const std::string &stock_relation_sha256,
                                                   const std::string &source_score_sha256,
                                                   const std::string &bundle_sha256);

        void require(bool ok, const std::string &message)
        {
            if (!ok)
                throw std::runtime_error(message);
        }

        double elapsed_ms(Clock::time_point start, Clock::time_point stop)
        {
            return std::chrono::duration<double, std::milli>(stop - start).count();
        }

        bool is_sha256_hex(const std::string &value)
        {
            return value.size() == 64 && std::all_of(value.begin(), value.end(), [](unsigned char c)
            {
                return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            });
        }

        std::string json_string(std::string_view value)
        {
            static constexpr char hex[] = "0123456789abcdef";
            std::string out{"\""};
            out.reserve(value.size() + 2);
            for (const unsigned char byte : value)
            {
                switch (byte)
                {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (byte < 0x20)
                    {
                        out += "\\u00";
                        out.push_back(hex[byte >> 4]);
                        out.push_back(hex[byte & 0x0f]);
                    }
                    else
                        out.push_back(static_cast<char>(byte));
                }
            }
            out.push_back('"');
            return out;
        }

        template <typename T>
        std::string json_array(const std::vector<T> &values, const auto &encode)
        {
            std::string out{"["};
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                if (i != 0)
                    out.push_back(',');
                out += encode(values[i]);
            }
            out.push_back(']');
            return out;
        }

        std::string inventory_json(const Inventory &inventory)
        {
            std::string out = "{\"scheme_id\":" + json_string(inventory.scheme_id) + ",\"commitments\":" +
                              json_array(inventory.commitments, [](const auto &x) { return json_string(x); }) + ",\"opening_groups\":[";
            for (std::size_t i = 0; i < inventory.openings.size(); ++i)
            {
                if (i != 0)
                    out.push_back(',');
                const auto &group = inventory.openings[i];
                out += "{\"label\":" + json_string(group.label) + ",\"members\":" +
                       json_array(group.members, [](const auto &x) { return json_string(x); }) +
                       ",\"point_challenge\":" + json_string(group.point_challenge) +
                       ",\"fold_challenge\":" + json_string(group.fold_challenge) +
                       ",\"fold_degree\":" + std::to_string(group.fold_degree) + "}";
            }
            out += "],\"fold_degree_sum\":" + std::to_string(inventory.fold_degree_sum) + "}";
            return out;
        }

        std::string decimal_add(std::string lhs, std::string_view rhs)
        {
            std::string out;
            out.reserve(std::max(lhs.size(), rhs.size()) + 1);
            std::size_t i = lhs.size(), j = rhs.size();
            unsigned carry = 0;
            while (i != 0 || j != 0 || carry != 0)
            {
                const unsigned a = i == 0 ? 0U : static_cast<unsigned>(lhs[--i] - '0');
                const unsigned b = j == 0 ? 0U : static_cast<unsigned>(rhs[--j] - '0');
                const unsigned value = a + b + carry;
                out.push_back(static_cast<char>('0' + (value % 10U)));
                carry = value / 10U;
            }
            std::reverse(out.begin(), out.end());
            return out;
        }

        std::string decimal_mul_small(std::string value, std::uint64_t multiplier)
        {
            if (multiplier == 0 || value == "0")
                return "0";
            require(multiplier <= (std::numeric_limits<std::uint64_t>::max() - 9U) / 10U,
                    "supplementary decimal security multiplier is too large");
            std::string out;
            out.reserve(value.size() + 24);
            std::uint64_t carry = 0;
            for (auto i = value.rbegin(); i != value.rend(); ++i)
            {
                const auto part = static_cast<std::uint64_t>(static_cast<unsigned>(*i - '0')) * multiplier + carry;
                out.push_back(static_cast<char>('0' + static_cast<unsigned>(part % 10U)));
                carry = part / 10U;
            }
            while (carry != 0)
            {
                out.push_back(static_cast<char>('0' + static_cast<unsigned>(carry % 10U)));
                carry /= 10U;
            }
            std::reverse(out.begin(), out.end());
            return out;
        }

        std::string decimal_pow2(unsigned exponent)
        {
            std::string out = "1";
            for (unsigned i = 0; i < exponent; ++i)
                out = decimal_mul_small(std::move(out), 2);
            return out;
        }

        int decimal_compare(std::string_view lhs, std::string_view rhs)
        {
            if (lhs.size() != rhs.size())
                return lhs.size() < rhs.size() ? -1 : 1;
            const auto cmp = lhs.compare(rhs);
            return cmp < 0 ? -1 : cmp > 0 ? 1 : 0;
        }

        std::string json_number_value(const std::string &json, std::string_view key, bool quoted)
        {
            const auto marker = "\"" + std::string(key) + "\":" + (quoted ? "\"" : "");
            const auto start = json.find(marker);
            if (start == std::string::npos)
                throw std::runtime_error("native mechanism security ledger is missing " + std::string(key));
            const auto value_start = start + marker.size();
            const auto value_end = quoted ? json.find('"', value_start) : json.find_first_not_of("0123456789", value_start);
            const auto end = quoted ? value_end : (value_end == std::string::npos ? json.size() : value_end);
            if (end == std::string::npos || end == value_start)
                throw std::runtime_error("native mechanism security ledger has an invalid " + std::string(key));
            const auto value = json.substr(value_start, end - value_start);
            if (!std::all_of(value.begin(), value.end(), [](unsigned char c) { return c >= '0' && c <= '9'; }))
                throw std::runtime_error("native mechanism security ledger has a non-decimal " + std::string(key));
            return value;
        }

        std::string scheme_id_for(Experiment experiment, Scheme scheme)
        {
            if (experiment == Experiment::Neighborhood)
                return exp3_inventory(scheme).scheme_id;
            return "exp2." + to_string(scheme) + ".v1";
        }

        Inventory inventory_for(const PublicStatement &statement, Experiment experiment, Scheme scheme)
        {
            Inventory out;
            if (experiment == Experiment::Neighborhood)
            {
                const auto descriptor = exp3_inventory(scheme);
                out.scheme_id = descriptor.scheme_id;
                out.commitments = descriptor.commitments;
                out.openings = descriptor.openings;
                out.fold_degree_sum = descriptor.fold_degree_sum;
                out.challenge_labels = exp3_security_budget_challenge_labels(scheme);
                return out;
            }

            const auto profile = exp2_profile(statement, scheme);
            out.scheme_id = scheme_id_for(experiment, scheme);
            out.commitments = exp2_commitment_labels(statement, scheme);
            out.challenge_labels = profile.challenge_labels;
            out.route_count = profile.route_count;
            out.tuple_width = profile.tuple_width;
            out.source_commitment_count = profile.source_commitment_count;
            out.auxiliary_commitment_count = profile.auxiliary_commitment_count;
            out.edge_feature_witnesses_per_edge = profile.edge_feature_witnesses_per_edge;
            out.edge_score_witnesses_per_edge = profile.edge_score_witnesses_per_edge;
            out.eta_compression_numerator = profile.eta_compression_numerator;
            out.tuple_identity_numerator = profile.tuple_identity_numerator;
            out.logup_denominator_numerator = profile.logup_denominator_numerator;
            out.quotient_identity_numerator = profile.quotient_identity_numerator;
            out.terminal_crpc_numerator = profile.terminal_crpc_numerator;
            out.fold_degree_sum = profile.opening_fold_numerator;
            out.width_fold_numerator = profile.width_fold_numerator;
            out.quotient_crs_numerator = profile.quotient_crs_numerator;
            out.openings.reserve(profile.opening_groups.size());
            for (const auto &group : profile.opening_groups)
            {
                std::string point;
                if (group.label.ends_with("/zeta"))
                    point = group.label;
                else if (group.label.ends_with("/zeta_next_node"))
                    point = "derive:" + group.label.substr(0, group.label.size() - std::string("/zeta_next_node").size()) + "/zeta*omega_N";
                else if (group.label.ends_with("/zeta_next_edge"))
                    point = "derive:" + group.label.substr(0, group.label.size() - std::string("/zeta_next_edge").size()) + "/zeta*omega_edge";
                else if (group.label.ends_with("/terminal_shifted"))
                    point = group.label.substr(0, group.label.size() - std::string("/terminal_shifted").size()) + "terminal_y";
                else if (group.label.ends_with("/terminal_edge"))
                    point = "derive:" + group.label.substr(0, group.label.size() - std::string("/terminal_edge").size()) + "terminal_y+delta_edge_minus_node";
                else if (group.label.ends_with("/terminal_fixed"))
                    point = "public:N:point_at(nodes)";
                else
                    throw std::runtime_error("supplementary lookup profile has an unknown point-group label");
                out.openings.push_back(InventoryGroup{group.label, group.members, std::move(point),
                                                      "mechanism_open_fold:v3:" + group.label,
                                                      static_cast<std::size_t>(group.fold_degree)});
            }
            if (out.openings.size() != exp2_opening_group_labels(statement, scheme).size())
                throw std::runtime_error("supplementary lookup inventory/profile group count mismatch");
            for (std::size_t i = 0; i < out.openings.size(); ++i)
                if (out.openings[i].label != exp2_opening_group_labels(statement, scheme)[i])
                    throw std::runtime_error("supplementary lookup inventory differs from the stock opening-label order");
            return out;
        }

        void validate_inventory(const Inventory &inventory)
        {
            std::set<std::string> commitments;
            for (const auto &label : inventory.commitments)
                require(!label.empty() && commitments.insert(label).second, "supplementary inventory contains duplicate commitment labels");
            std::set<std::string> groups;
            std::uint64_t fold_sum = 0;
            for (const auto &group : inventory.openings)
            {
                require(!group.label.empty() && groups.insert(group.label).second && !group.members.empty() &&
                            !group.point_challenge.empty() && !group.fold_challenge.empty() &&
                            group.members.size() == group.fold_degree + 1,
                        "supplementary inventory contains an invalid or duplicate opening group");
                std::set<std::string> members;
                for (const auto &member : group.members)
                    require(commitments.contains(member) && members.insert(member).second,
                            "supplementary opening group has an unknown or duplicate commitment member");
                if (group.fold_degree > std::numeric_limits<std::uint64_t>::max() - fold_sum)
                    throw std::runtime_error("supplementary fold-degree inventory overflows uint64");
                fold_sum += group.fold_degree;
            }
            require(fold_sum == inventory.fold_degree_sum, "supplementary inventory fold-degree sum mismatch");
        }

        std::string security_budget_json(const PublicStatement &statement, Experiment experiment, Scheme scheme,
                                         const Inventory &inventory)
        {
            const auto native_json = mechanism::internal::security_budget_ledger_json(statement);
            const auto challenge_count = inventory.challenge_labels.size();
            const auto group_count = inventory.openings.size();
            const auto assumption_terms = group_count + 2; // point-group KZG games + random oracle + registry binding
            std::string unamplified;
            std::string quotient_crs;
            std::string field_error;
            std::string crs_error;
            std::string total_error;
            std::string threshold;
            std::uint64_t field_unamplified_value = 0;

            if (experiment == Experiment::Lookup)
            {
                const auto add_checked = [](std::uint64_t &sum, std::uint64_t value)
                {
                    if (value > std::numeric_limits<std::uint64_t>::max() - sum)
                        throw std::runtime_error("supplementary lookup soundness numerator overflow");
                    sum += value;
                };
                const auto profile = exp2_profile(statement, scheme);
                require(profile.meets_target && profile.opening_fold_numerator == inventory.fold_degree_sum &&
                            profile.fiat_shamir_query_budget_max == kFiatShamirQueryBudgetMax &&
                            profile.field_bound_bits == 254 && profile.target_security_bits == 120 &&
                            profile.kzg_point_group_games == group_count &&
                            profile.total_128bit_assumption_terms == assumption_terms,
                        "reviewed lookup security profile does not match its opening inventory");
                add_checked(field_unamplified_value, inventory.eta_compression_numerator);
                add_checked(field_unamplified_value, inventory.tuple_identity_numerator);
                add_checked(field_unamplified_value, inventory.logup_denominator_numerator);
                add_checked(field_unamplified_value, inventory.quotient_identity_numerator);
                add_checked(field_unamplified_value, inventory.terminal_crpc_numerator);
                add_checked(field_unamplified_value, inventory.fold_degree_sum);
                add_checked(field_unamplified_value, inventory.width_fold_numerator);
                require(field_unamplified_value == profile.field_unamplified_numerator,
                        "lookup soundness numerator does not match the reviewed profile");
                unamplified = std::to_string(profile.field_unamplified_numerator);
                quotient_crs = std::to_string(inventory.quotient_crs_numerator);
                field_error = profile.field_error_numerator_decimal;
                crs_error = profile.crs_error_numerator_decimal;
                threshold = profile.target_error_numerator_decimal;
                total_error = profile.total_error_numerator_decimal;
            }
            else
            {
                unamplified = json_number_value(native_json, "unamplified_numerator", true);
                quotient_crs = json_number_value(native_json, "numerator", true);
                threshold = json_number_value(native_json, "target_numerator_threshold", true);
                const auto base_unamplified = static_cast<std::uint64_t>(std::stoull(unamplified));
                if (scheme == Scheme::IndependentBatchedKzg)
                {
                    require(base_unamplified < std::numeric_limits<std::uint64_t>::max(), "EXP3 batched security numerator overflow");
                    field_unamplified_value = base_unamplified + 1; // eight-member group: degree 7 instead of two degree-3 groups
                    unamplified = std::to_string(field_unamplified_value);
                }
                else
                    field_unamplified_value = base_unamplified;
                field_error = decimal_mul_small(unamplified, kFiatShamirQueryBudgetMax);
                crs_error = decimal_mul_small(quotient_crs, kFiatShamirQueryBudgetMax);
                total_error = decimal_add(decimal_add(field_error, crs_error),
                                          decimal_mul_small(decimal_pow2(128), assumption_terms));
            }

            const auto meets_target = decimal_compare(total_error, threshold) <= 0 && challenge_count <= kFiatShamirQueryBudgetMax;
            if (!meets_target)
                throw std::runtime_error("scheme-specific supplementary security ledger does not meet the 120-bit target");

            std::string out = "{\"format\":\"zkgat_supplementary_security_budget_v1\",\"scheme_id\":" +
                              json_string(inventory.scheme_id) + ",\"target_bits\":120,\"bound_kind\":\"conservative_exact\"";
            out += ",\"field_bound_bits\":254,\"fiat_shamir_query_budget_max\":" + std::to_string(kFiatShamirQueryBudgetMax);
            out += ",\"fiat_shamir_challenge_count\":" + std::to_string(challenge_count) +
                   ",\"fiat_shamir_challenge_inventory\":" +
                   json_array(inventory.challenge_labels, [](const auto &x) { return json_string(x); });
            out += ",\"opening_group_count\":" + std::to_string(group_count) +
                   ",\"opening_fold_numerator\":" + std::to_string(inventory.fold_degree_sum) +
                   ",\"kzg_point_group_games\":" + std::to_string(group_count) +
                   ",\"total_128bit_assumption_terms\":" + std::to_string(assumption_terms);
            out += ",\"field_unamplified_numerator\":" + json_string(unamplified) +
                   ",\"field_error_numerator\":" + json_string(field_error) +
                   ",\"quotient_crs_numerator\":" + json_string(quotient_crs) +
                   ",\"crs_error_numerator\":" + json_string(crs_error) +
                   ",\"total_error_numerator\":" + json_string(total_error) +
                   ",\"target_numerator_threshold\":" + json_string(threshold) +
                   ",\"meets_target\":true";
            if (experiment == Experiment::Lookup)
            {
                const auto profile = exp2_profile(statement, scheme);
                out += ",\"route_count\":" + std::to_string(inventory.route_count) +
                       ",\"tuple_width\":" + std::to_string(inventory.tuple_width) +
                       ",\"source_commitments\":" + std::to_string(inventory.source_commitment_count) +
                       ",\"auxiliary_commitments\":" + std::to_string(inventory.auxiliary_commitment_count) +
                       ",\"edge_feature_witnesses_per_edge\":" + std::to_string(inventory.edge_feature_witnesses_per_edge) +
                       ",\"edge_score_witnesses_per_edge\":" + std::to_string(inventory.edge_score_witnesses_per_edge) +
                       ",\"eta_compression_formula\":\"R*C(N_domain+E_domain,2)*(tuple_width-1)\"" +
                       ",\"eta_compression_numerator\":" + std::to_string(inventory.eta_compression_numerator) +
                       ",\"tuple_identity_formula\":\"R*(2*SRS+N_domain+E_domain)\"" +
                       ",\"tuple_identity_numerator\":" + std::to_string(inventory.tuple_identity_numerator) +
                       ",\"logup_denominator_numerator\":" + std::to_string(inventory.logup_denominator_numerator) +
                       ",\"quotient_identity_numerator\":" + std::to_string(inventory.quotient_identity_numerator) +
                       ",\"terminal_crpc_numerator\":" + std::to_string(inventory.terminal_crpc_numerator) +
                       ",\"width_fold_numerator\":" + std::to_string(inventory.width_fold_numerator) +
                       ",\"quotient_crs_mask_numerator\":" + std::to_string(inventory.quotient_crs_numerator) +
                       ",\"logup_denominator_formula\":\"R*(N+E)\"" +
                       ",\"quotient_identity_formula\":\"R*((2*SRS+N)+(2*SRS+E)+(SRS+2*N)+(SRS+E))\"" +
                       ",\"terminal_crpc_formula\":\"R*SRS\"" +
                       ",\"quotient_crs_mask_formula\":\"R*(2*(N_domain+8)+2*(E_domain+8))\"" +
                       ",\"field_unamplified_formula\":\"eta_compression+tuple_identity+logup_denominator+quotient_identity+terminal_crpc+opening_fold+width_fold\"" +
                       ",\"field_error_formula\":\"field_unamplified_numerator*fiat_shamir_query_budget_max\"" +
                       ",\"crs_error_formula\":\"quotient_crs_mask_numerator*fiat_shamir_query_budget_max\"" +
                       ",\"total_error_formula\":\"field_error+crs_error+2^128*total_128bit_assumption_terms\"" +
                       ",\"scalar_modulus_decimal\":" + json_string(profile.scalar_modulus_decimal) +
                       ",\"field_denominator_decimal\":" + json_string(profile.field_denominator_decimal) +
                       ",\"crs_denominator_decimal\":" + json_string(profile.crs_denominator_decimal) +
                       ",\"max_field_identity_degree\":" + std::to_string(profile.max_field_identity_degree) +
                       ",\"max_field_excluded_roots\":" + std::to_string(profile.max_field_excluded_roots) +
                       ",\"registry_assumption_terms\":" + std::to_string(profile.registry_assumption_terms) +
                       ",\"random_oracle_assumption_terms\":" + std::to_string(profile.random_oracle_assumption_terms) +
                       ",\"computational_assumption_bits\":" + std::to_string(profile.computational_assumption_bits) +
                       ",\"kzg_assumption_bits\":" + std::to_string(profile.required_kzg_assumption_bits) +
                       ",\"fiat_shamir_security_bits\":" + std::to_string(profile.required_fiat_shamir_assumption_bits) +
                       ",\"kzg_assumption_profile_id\":\"shifted_kzg_divisibility\"" +
                       ",\"fiat_shamir_assumption_profile_id\":\"transcript_sha256_reject_zero_v3\"" +
                       ",\"registry_assumption_id\":\"mechanism_schema_transcript_binding_v1\"" +
                       ",\"field_denominator_formula\":\"scalar_modulus-max_field_identity_degree\"" +
                       ",\"crs_denominator_formula\":\"scalar_modulus-(max(node_domain_size,edge_domain_size)+1)\"" ;
            }
            else
            {
                out += ",\"native_base_security_ledger_sha256\":" +
                       json_string(statement.security_budget_ledger_sha256) +
                       ",\"opening_fold_delta_vs_native_control\":" +
                       std::to_string(scheme == Scheme::IndependentBatchedKzg ? 1 : 0);
            }
            out += "}";
            return out;
        }

        std::string make_statement_envelope(Experiment experiment, Scheme scheme, const std::string &scheme_id,
                                            const PublicStatement &statement, const std::string &source_relation_sha256,
                                            const std::string &source_score_sha256,
                                            const std::string &inventory_bytes, const std::string &security_bytes)
        {
            const auto native = statement.canonical_json();
            const auto native_hash = mechanism::internal::sha256_hex(native);
            const auto inventory_hash = mechanism::internal::sha256_hex(inventory_bytes);
            const auto security_hash = mechanism::internal::sha256_hex(security_bytes);
            return "{\"format\":" + json_string(kStatementMagic) + ",\"experiment\":" + json_string(to_string(experiment)) +
                   ",\"scheme\":" + json_string(to_string(scheme)) + ",\"scheme_id\":" + json_string(scheme_id) +
                   ",\"source_relation_sha256\":" + json_string(source_relation_sha256) +
                   ",\"source_score_sha256\":" + json_string(source_score_sha256) +
                   ",\"native_statement_sha256\":" + json_string(native_hash) +
                   ",\"inventory_sha256\":" + json_string(inventory_hash) +
                   ",\"security_budget_sha256\":" + json_string(security_hash) +
                   ",\"inventory\":" + inventory_bytes + ",\"security_budget\":" + security_bytes +
                   ",\"native_statement\":" + native + "}";
        }

        class OuterReader
        {
        public:
            explicit OuterReader(const std::string &bytes) : bytes_(bytes) {}
            void token(std::string_view value)
            {
                if (bytes_.compare(pos_, value.size(), value) != 0)
                    throw std::runtime_error("supplementary statement envelope is not canonical JSON");
                pos_ += value.size();
            }
            std::string string()
            {
                token("\"");
                const auto start = pos_;
                while (pos_ < bytes_.size() && bytes_[pos_] != '"')
                {
                    if (bytes_[pos_] == '\\' || static_cast<unsigned char>(bytes_[pos_]) < 0x20)
                        throw std::runtime_error("supplementary envelope strings must use canonical unescaped values");
                    ++pos_;
                }
                if (pos_ == bytes_.size())
                    throw std::runtime_error("supplementary envelope has an unterminated string");
                const auto value = bytes_.substr(start, pos_ - start);
                ++pos_;
                return value;
            }
            std::string object()
            {
                const auto start = pos_;
                token("{");
                std::size_t depth = 1;
                bool in_string = false;
                bool escaped = false;
                while (pos_ < bytes_.size())
                {
                    const char ch = bytes_[pos_++];
                    if (in_string)
                    {
                        if (escaped)
                            escaped = false;
                        else if (ch == '\\')
                            escaped = true;
                        else if (ch == '"')
                            in_string = false;
                        continue;
                    }
                    if (ch == '"')
                        in_string = true;
                    else if (ch == '{')
                        ++depth;
                    else if (ch == '}' && --depth == 0)
                        return bytes_.substr(start, pos_ - start);
                }
                throw std::runtime_error("supplementary statement envelope contains a truncated JSON object");
            }
            bool done() const { return pos_ == bytes_.size(); }

        private:
            const std::string &bytes_;
            std::size_t pos_ = 0;
        };

        Envelope parse_statement_envelope(const std::string &bytes)
        {
            OuterReader reader(bytes);
            Envelope out;
            reader.token("{\"format\":");
            require(reader.string() == kStatementMagic, "unsupported supplementary statement envelope");
            reader.token(",\"experiment\":");
            out.experiment = parse_experiment(reader.string());
            reader.token(",\"scheme\":");
            out.scheme = parse_scheme(reader.string());
            reader.token(",\"scheme_id\":");
            out.scheme_id = reader.string();
            reader.token(",\"source_relation_sha256\":");
            out.source_relation_sha256 = reader.string();
            reader.token(",\"source_score_sha256\":");
            out.source_score_sha256 = reader.string();
            reader.token(",\"native_statement_sha256\":");
            out.native_statement_sha256 = reader.string();
            reader.token(",\"inventory_sha256\":");
            out.inventory_sha256 = reader.string();
            reader.token(",\"security_budget_sha256\":");
            out.security_budget_sha256 = reader.string();
            reader.token(",\"inventory\":");
            out.inventory_json = reader.object();
            reader.token(",\"security_budget\":");
            out.security_budget_json = reader.object();
            reader.token(",\"native_statement\":");
            out.native_statement_json = reader.object();
            reader.token("}");
            require(reader.done(), "supplementary statement envelope has trailing bytes");
            require(is_sha256_hex(out.source_relation_sha256) && is_sha256_hex(out.source_score_sha256) &&
                        is_sha256_hex(out.native_statement_sha256) && is_sha256_hex(out.inventory_sha256) &&
                        is_sha256_hex(out.security_budget_sha256), "supplementary statement envelope has a malformed digest");
            require(mechanism::internal::sha256_hex(out.native_statement_json) == out.native_statement_sha256,
                    "supplementary statement envelope native statement digest mismatch");
            out.statement = PublicStatement::parse_canonical_json(out.native_statement_json);
            require(is_sha256_hex(out.statement.real_input_bundle_sha256) &&
                        is_sha256_hex(out.statement.real_input_witness_sha256) &&
                        is_sha256_hex(out.statement.real_input_metadata_sha256) &&
                        is_sha256_hex(out.statement.checkpoint_bundle_sha256) &&
                        is_sha256_hex(out.statement.input_source_manifest_sha256) &&
                        out.statement.pair_input_commitment_sha256 ==
                            supplementary_relation_sha256(out.source_relation_sha256, out.source_score_sha256,
                                                          out.statement.real_input_bundle_sha256),
                    "supplementary source relation does not bind the canonical score digest and full real-input bundle");
            out.inventory = inventory_for(out.statement, out.experiment, out.scheme);
            validate_inventory(out.inventory);
            require(out.scheme_id == scheme_id_for(out.experiment, out.scheme) && out.scheme_id == out.inventory.scheme_id,
                    "supplementary statement scheme identity does not match its inventory");
            const auto expected_inventory_json = inventory_json(out.inventory);
            const auto expected_security_json = security_budget_json(out.statement, out.experiment, out.scheme, out.inventory);
            require(expected_inventory_json == out.inventory_json && expected_security_json == out.security_budget_json,
                    "supplementary statement inventory or security ledger differs from the reviewed scheme schema");
            require(mechanism::internal::sha256_hex(expected_inventory_json) == out.inventory_sha256 &&
                        mechanism::internal::sha256_hex(expected_security_json) == out.security_budget_sha256,
                    "supplementary statement inventory/security digest mismatch");
            const auto expected = make_statement_envelope(out.experiment, out.scheme, out.scheme_id, out.statement,
                                                          out.source_relation_sha256, out.source_score_sha256,
                                                          expected_inventory_json, expected_security_json);
            require(expected == bytes, "supplementary statement envelope is not in its unique canonical encoding");
            out.bytes = bytes;
            out.statement_sha256 = mechanism::internal::sha256_hex(bytes);
            return out;
        }

        void append_u32(std::vector<std::uint8_t> &out, std::uint32_t value)
        {
            for (unsigned i = 0; i < 4; ++i)
                out.push_back(static_cast<std::uint8_t>(value >> (8U * i)));
        }

        void append_u64(std::vector<std::uint8_t> &out, std::uint64_t value)
        {
            for (unsigned i = 0; i < 8; ++i)
                out.push_back(static_cast<std::uint8_t>(value >> (8U * i)));
        }

        void append_string(std::vector<std::uint8_t> &out, std::string_view value)
        {
            if (value.size() > std::numeric_limits<std::uint32_t>::max())
                throw std::runtime_error("supplementary proof envelope string exceeds its codec bound");
            append_u32(out, static_cast<std::uint32_t>(value.size()));
            out.insert(out.end(), value.begin(), value.end());
        }

        void append_field(std::vector<std::uint8_t> &out, const Field &value)
        {
            std::array<std::uint8_t, 32> encoded{};
            const auto count = value.write_little_endian(encoded.data(), encoded.size());
            require(count > 0 && count <= encoded.size(), "canonical score source field has an invalid encoding length");
            append_u32(out, static_cast<std::uint32_t>(count));
            out.insert(out.end(), encoded.begin(), encoded.begin() + static_cast<std::ptrdiff_t>(count));
        }

        std::string canonical_source_score_sha256(const RealMechanismInput &input,
                                                   const std::vector<std::int64_t> &source_scores)
        {
            const auto &w = input.witness;
            require(w.h_prime.size() == w.node_count && source_scores.size() == w.node_count &&
                        w.h_prime_raw.size() == w.node_count &&
                        w.edge_src_indices.size() == w.edge_count && w.edge_dst_indices.size() == w.edge_count,
                    "canonical score source does not contain the complete H-prime, e_src, and topology arrays");
            std::vector<std::uint8_t> bytes;
            append_string(bytes, "zkgat-supplementary-canonical-score-source-v1");
            append_string(bytes, input.dataset);
            append_string(bytes, input.input_preprocess_id);
            append_u64(bytes, w.node_count);
            append_u64(bytes, w.edge_count);
            append_u64(bytes, w.width);
            append_u64(bytes, w.node_ptr.size());
            for (const auto value : w.node_ptr)
                append_u64(bytes, value);
            append_u64(bytes, w.edge_ptr.size());
            for (const auto value : w.edge_ptr)
                append_u64(bytes, value);
            append_u64(bytes, w.edge_src_indices.size());
            for (const auto value : w.edge_src_indices)
                append_u64(bytes, value);
            append_u64(bytes, w.edge_dst_indices.size());
            for (const auto value : w.edge_dst_indices)
                append_u64(bytes, value);
            append_u64(bytes, w.node_count);
            for (std::size_t node = 0; node < w.node_count; ++node)
            {
                require(w.h_prime[node].size() == w.width && w.h_prime_raw[node].size() == w.width,
                        "canonical score source H-prime row has an invalid width");
                for (std::size_t lane = 0; lane < w.width; ++lane)
                    append_field(bytes, w.h_prime[node][lane]);
                const auto source_score_field = Field::from_signed(source_scores[node]);
                if (w.e_src_raw.size() == w.node_count)
                    require(w.e_src_raw[node] == source_scores[node],
                            "canonical score source integer differs from the prepared source-score vector");
                if (w.e_src.size() == w.node_count)
                    require(w.e_src[node] == source_score_field,
                            "canonical score source field differs from its prepared integer value");
                append_u64(bytes, static_cast<std::uint64_t>(source_scores[node]));
                append_field(bytes, source_score_field);
            }
            return mechanism::internal::sha256_hex(
                std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
        }

        std::string canonical_source_score_sha256(const RealMechanismInput &input)
        {
            return canonical_source_score_sha256(input, input.witness.e_src_raw);
        }

        std::string canonical_pointer_topology_sha256(const mechanism::internal::RealMechanismInput &input)
        {
            const auto &w = input.witness;
            require(w.node_ptr.size() >= 2 && w.node_ptr.size() == w.edge_ptr.size(),
                    "score source topology pointer arrays have inconsistent lengths");
            require(w.edge_src_indices.size() == w.edge_count && w.edge_dst_indices.size() == w.edge_count,
                    "score source topology arrays are incomplete");
            std::vector<std::uint8_t> bytes;
            append_string(bytes, "zkgat-supplementary-score-source-topology-v1");
            append_u64(bytes, w.node_count);
            append_u64(bytes, w.edge_count);
            append_u64(bytes, w.node_ptr.size() - 1);
            append_u64(bytes, w.node_ptr.size());
            for (const auto value : w.node_ptr)
                append_u64(bytes, value);
            append_u64(bytes, w.edge_ptr.size());
            for (const auto value : w.edge_ptr)
                append_u64(bytes, value);
            append_u64(bytes, w.edge_src_indices.size());
            for (const auto value : w.edge_src_indices)
                append_u64(bytes, value);
            append_u64(bytes, w.edge_dst_indices.size());
            for (const auto value : w.edge_dst_indices)
                append_u64(bytes, value);
            return mechanism::internal::sha256_hex(
                std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
        }

        std::string canonical_h_prime_sha256(const mechanism::internal::RealMechanismInput &input)
        {
            const auto &w = input.witness;
            require(w.h_prime_raw.size() == w.node_count && w.h_prime.size() == w.node_count,
                    "score source H-prime arrays are incomplete");
            std::vector<std::uint8_t> bytes;
            append_string(bytes, "zkgat-supplementary-score-source-h-prime-v1");
            append_u64(bytes, w.node_count);
            append_u64(bytes, w.width);
            for (std::size_t node = 0; node < w.node_count; ++node)
            {
                require(w.h_prime_raw[node].size() == w.width && w.h_prime[node].size() == w.width,
                        "score source H-prime row has an invalid width");
                for (std::size_t lane = 0; lane < w.width; ++lane)
                {
                    require(Field::from_signed(w.h_prime_raw[node][lane]) == w.h_prime[node][lane],
                            "score source H-prime field differs from its prepared integer value");
                    append_u64(bytes, static_cast<std::uint64_t>(w.h_prime_raw[node][lane]));
                    append_field(bytes, w.h_prime[node][lane]);
                }
            }
            return mechanism::internal::sha256_hex(
                std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
        }

        std::string canonical_score_array_sha256(const std::vector<std::int64_t> &values)
        {
            std::vector<std::uint8_t> bytes;
            append_string(bytes, "zkgat-supplementary-score-source-values-v1");
            append_u64(bytes, values.size());
            for (const auto value : values)
                append_u64(bytes, static_cast<std::uint64_t>(value));
            return mechanism::internal::sha256_hex(
                std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
        }

        std::string sha256_path(const std::filesystem::path &path, std::size_t maximum_bytes = 1U << 30U)
        {
            const auto bytes = mechanism::internal::read_binary_file(path.string(), maximum_bytes);
            return mechanism::internal::sha256_hex(
                std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
        }

        std::filesystem::path resolve_under_project_root(const std::filesystem::path &project_root, const std::string &value)
        {
            const std::filesystem::path candidate(value);
            return std::filesystem::weakly_canonical(candidate.is_absolute() ? candidate : project_root / candidate);
        }

        std::string checkpoint_directory_sha256(const std::filesystem::path &root)
        {
            std::error_code error;
            const auto resolved_root = std::filesystem::canonical(root, error);
            require(!error && !resolved_root.empty() && std::filesystem::is_directory(resolved_root),
                    "canonical score source checkpoint directory is missing");
            std::set<std::filesystem::path> resolved_paths;
            std::set<std::filesystem::path> visited_directories;
            std::function<void(const std::filesystem::path &)> visit_directory = [&](const std::filesystem::path &directory)
            {
                std::error_code visit_error;
                const auto canonical_directory = std::filesystem::canonical(directory, visit_error);
                require(!visit_error, "cannot resolve canonical score source checkpoint directory");
                if (!visited_directories.insert(canonical_directory).second)
                    return;
                std::filesystem::directory_iterator it(canonical_directory, std::filesystem::directory_options::none, visit_error), end;
                require(!visit_error, "cannot enumerate canonical score source checkpoint directory");
                while (it != end)
                {
                    const auto resolved = std::filesystem::canonical(it->path(), visit_error);
                    require(!visit_error, "cannot resolve canonical score source checkpoint entry");
                    const auto status = std::filesystem::status(resolved, visit_error);
                    require(!visit_error, "cannot inspect canonical score source checkpoint entry");
                    if (std::filesystem::is_directory(status))
                        visit_directory(resolved);
                    else if (std::filesystem::is_regular_file(status))
                        resolved_paths.insert(resolved);
                    it.increment(visit_error);
                    require(!visit_error, "cannot continue canonical score source checkpoint inventory");
                }
            };
            visit_directory(resolved_root);
            std::string material;
            for (const auto &path : resolved_paths)
            {
                material += path.string();
                material.push_back('\0');
                material += sha256_path(path, 1ULL << 31U);
                material.push_back('\n');
            }
            require(!resolved_paths.empty(), "canonical score source checkpoint inventory is empty");
            return mechanism::internal::sha256_hex(material);
        }

        struct ScoreSourceSidecar
        {
            std::string dataset;
            std::string input_preprocess_id;
            std::string model_arch_id;
            std::string model_param_id;
            std::string quant_cfg_id;
            std::string static_table_id;
            std::string config_sha256;
            std::string checkpoint_bundle_sha256;
            std::string source_manifest_sha256;
            std::string input_bundle_sha256;
            std::string input_metadata_sha256;
            std::string input_witness_sha256;
            std::string pointer_topology_sha256;
            std::string h_prime_sha256;
            std::string source_score_sha256;
            std::string score_array_sha256;
            std::string producer_id = "gatzk::protocol::extract_layer0_head0_mechanism_witness:layer0_head0";
            std::string producer_binary_sha256;
            std::size_t nodes = 0;
            std::size_t edges = 0;
            std::size_t graphs = 0;
            std::size_t width = 0;
            std::vector<std::size_t> node_ptr;
            std::vector<std::size_t> edge_ptr;
            std::vector<std::int64_t> scores;
        };

        std::vector<std::uint8_t> encode_score_source_sidecar(const ScoreSourceSidecar &sidecar)
        {
            require(sidecar.nodes > 0 && sidecar.edges >= sidecar.nodes && sidecar.graphs > 0 && sidecar.width == 8 &&
                        sidecar.scores.size() == sidecar.nodes,
                    "canonical score source sidecar has an invalid shape");
            std::vector<std::uint8_t> out{'G','Z','K','S','C','O','R','1'};
            append_u32(out, 1);
            for (const auto *text : {&sidecar.dataset, &sidecar.input_preprocess_id, &sidecar.model_arch_id, &sidecar.model_param_id,
                                     &sidecar.quant_cfg_id, &sidecar.static_table_id, &sidecar.config_sha256,
                                     &sidecar.checkpoint_bundle_sha256, &sidecar.source_manifest_sha256,
                                     &sidecar.input_bundle_sha256, &sidecar.input_metadata_sha256, &sidecar.input_witness_sha256,
                                     &sidecar.pointer_topology_sha256, &sidecar.h_prime_sha256, &sidecar.source_score_sha256,
                                     &sidecar.score_array_sha256, &sidecar.producer_id, &sidecar.producer_binary_sha256})
                append_string(out, *text);
            append_u64(out, sidecar.nodes);
            append_u64(out, sidecar.edges);
            append_u64(out, sidecar.graphs);
            append_u64(out, sidecar.width);
            append_u64(out, sidecar.node_ptr.size());
            for (const auto value : sidecar.node_ptr)
                append_u64(out, value);
            append_u64(out, sidecar.edge_ptr.size());
            for (const auto value : sidecar.edge_ptr)
                append_u64(out, value);
            append_u64(out, sidecar.scores.size());
            for (const auto value : sidecar.scores)
                append_u64(out, static_cast<std::uint64_t>(value));
            return out;
        }

        std::string supplementary_relation_sha256(const std::string &stock_relation_sha256,
                                                   const std::string &source_score_sha256,
                                                   const std::string &bundle_sha256)
        {
            require(is_sha256_hex(stock_relation_sha256) && is_sha256_hex(source_score_sha256) &&
                        is_sha256_hex(bundle_sha256),
                    "supplementary source relation contains a malformed SHA-256 digest");
            std::vector<std::uint8_t> bytes;
            append_string(bytes, "zkgat-supplementary-real-relation-v1");
            append_string(bytes, stock_relation_sha256);
            append_string(bytes, source_score_sha256);
            append_string(bytes, bundle_sha256);
            return mechanism::internal::sha256_hex(
                std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
        }

        class BinaryReader
        {
        public:
            explicit BinaryReader(const std::vector<std::uint8_t> &bytes) : bytes_(bytes) {}
            void require_bytes(std::size_t count) const
            {
                if (position_ > bytes_.size() || bytes_.size() - position_ < count)
                    throw std::runtime_error("supplementary proof envelope is truncated");
            }
            std::uint32_t u32()
            {
                require_bytes(4);
                std::uint32_t value = 0;
                for (unsigned i = 0; i < 4; ++i)
                    value |= static_cast<std::uint32_t>(bytes_[position_++]) << (i * 8U);
                return value;
            }
            std::uint64_t u64()
            {
                require_bytes(8);
                std::uint64_t value = 0;
                for (unsigned i = 0; i < 8; ++i)
                    value |= static_cast<std::uint64_t>(bytes_[position_++]) << (i * 8U);
                return value;
            }
            std::string string(std::size_t max_size = 1U << 20)
            {
                const auto count = u32();
                if (count > max_size)
                    throw std::runtime_error("supplementary proof envelope string exceeds its read bound");
                require_bytes(count);
                std::string out(reinterpret_cast<const char *>(bytes_.data() + position_), count);
                position_ += count;
                return out;
            }
            std::vector<std::uint8_t> bytes(std::size_t count)
            {
                require_bytes(count);
                std::vector<std::uint8_t> out(bytes_.begin() + static_cast<std::ptrdiff_t>(position_),
                                              bytes_.begin() + static_cast<std::ptrdiff_t>(position_ + count));
                position_ += count;
                return out;
            }
            bool done() const { return position_ == bytes_.size(); }
            std::size_t position() const { return position_; }

        private:
            const std::vector<std::uint8_t> &bytes_;
            std::size_t position_ = 0;
        };

        ScoreSourceSidecar decode_score_source_sidecar(const std::vector<std::uint8_t> &bytes)
        {
            static constexpr std::array<std::uint8_t, 8> magic{'G','Z','K','S','C','O','R','1'};
            require(bytes.size() >= magic.size() && std::equal(magic.begin(), magic.end(), bytes.begin()),
                    "canonical score source sidecar magic is invalid");
            std::vector<std::uint8_t> body(bytes.begin() + static_cast<std::ptrdiff_t>(magic.size()), bytes.end());
            BinaryReader reader(body);
            require(reader.u32() == 1, "unsupported canonical score source sidecar version");
            ScoreSourceSidecar out;
            out.dataset = reader.string(128);
            out.input_preprocess_id = reader.string(256);
            out.model_arch_id = reader.string(256);
            out.model_param_id = reader.string(256);
            out.quant_cfg_id = reader.string(256);
            out.static_table_id = reader.string(256);
            out.config_sha256 = reader.string(64);
            out.checkpoint_bundle_sha256 = reader.string(64);
            out.source_manifest_sha256 = reader.string(64);
            out.input_bundle_sha256 = reader.string(64);
            out.input_metadata_sha256 = reader.string(64);
            out.input_witness_sha256 = reader.string(64);
            out.pointer_topology_sha256 = reader.string(64);
            out.h_prime_sha256 = reader.string(64);
            out.source_score_sha256 = reader.string(64);
            out.score_array_sha256 = reader.string(64);
            out.producer_id = reader.string(256);
            out.producer_binary_sha256 = reader.string(64);
            const auto read_shape = [&](const char *name)
            {
                const auto value = reader.u64();
                require(value <= std::numeric_limits<std::size_t>::max(),
                        std::string("canonical score source ") + name + " exceeds size_t");
                return static_cast<std::size_t>(value);
            };
            out.nodes = read_shape("node count");
            out.edges = read_shape("edge count");
            out.graphs = read_shape("graph count");
            out.width = read_shape("width");
            const auto node_ptr_count = read_shape("node pointer count");
            require(node_ptr_count == out.graphs + 1,
                    "canonical score source sidecar node-boundary count does not match graph count");
            out.node_ptr.reserve(node_ptr_count);
            for (std::size_t i = 0; i < node_ptr_count; ++i)
                out.node_ptr.push_back(read_shape("node pointer"));
            const auto edge_ptr_count = read_shape("edge pointer count");
            require(edge_ptr_count == out.graphs + 1,
                    "canonical score source sidecar edge-boundary count does not match graph count");
            out.edge_ptr.reserve(edge_ptr_count);
            for (std::size_t i = 0; i < edge_ptr_count; ++i)
                out.edge_ptr.push_back(read_shape("edge pointer"));
            const auto score_count = read_shape("score count");
            require(out.nodes > 0 && out.edges >= out.nodes && out.graphs > 0 && out.graphs <= out.nodes &&
                        out.width == 8 && score_count == out.nodes && score_count <= (1U << 20U),
                    "canonical score source sidecar has an invalid registered workload shape");
            require(out.node_ptr.front() == 0 && out.node_ptr.back() == out.nodes && out.edge_ptr.front() == 0 &&
                        out.edge_ptr.back() == out.edges && std::is_sorted(out.node_ptr.begin(), out.node_ptr.end()) &&
                        std::is_sorted(out.edge_ptr.begin(), out.edge_ptr.end()),
                    "canonical score source sidecar graph boundaries are invalid");
            out.scores.reserve(score_count);
            for (std::size_t i = 0; i < score_count; ++i)
                out.scores.push_back(static_cast<std::int64_t>(reader.u64()));
            require(reader.done(), "canonical score source sidecar has trailing bytes");
            for (const auto *digest : {&out.config_sha256, &out.checkpoint_bundle_sha256, &out.source_manifest_sha256,
                                       &out.input_bundle_sha256, &out.input_metadata_sha256, &out.input_witness_sha256,
                                       &out.pointer_topology_sha256, &out.h_prime_sha256, &out.source_score_sha256,
                                       &out.score_array_sha256, &out.producer_binary_sha256})
                require(is_sha256_hex(*digest), "canonical score source sidecar contains a malformed digest");
            require(out.producer_id == "gatzk::protocol::extract_layer0_head0_mechanism_witness:layer0_head0",
                    "canonical score source sidecar uses an unrecognized production extractor identity");
            require(canonical_score_array_sha256(out.scores) == out.score_array_sha256,
                    "canonical score source sidecar score-array digest mismatch");
            return out;
        }

        struct ProofEnvelope
        {
            std::string experiment;
            std::string scheme;
            std::string scheme_id;
            std::string statement_sha256;
            std::string inventory_sha256;
            std::string security_budget_sha256;
            std::vector<std::uint8_t> native_proof_bytes;
        };

        std::vector<std::uint8_t> encode_proof_envelope(const Envelope &statement, const std::vector<std::uint8_t> &native)
        {
            std::vector<std::uint8_t> out(kProofMagic.begin(), kProofMagic.end());
            append_u32(out, 1);
            append_string(out, to_string(statement.experiment));
            append_string(out, to_string(statement.scheme));
            append_string(out, statement.scheme_id);
            append_string(out, statement.statement_sha256);
            append_string(out, statement.inventory_sha256);
            append_string(out, statement.security_budget_sha256);
            append_u64(out, native.size());
            out.insert(out.end(), native.begin(), native.end());
            return out;
        }

        ProofEnvelope decode_proof_envelope(const std::vector<std::uint8_t> &bytes)
        {
            if (bytes.size() < kProofMagic.size() || !std::equal(kProofMagic.begin(), kProofMagic.end(), bytes.begin()))
                throw std::runtime_error("supplementary proof envelope magic is invalid");
            std::vector<std::uint8_t> body(bytes.begin() + static_cast<std::ptrdiff_t>(kProofMagic.size()), bytes.end());
            BinaryReader reader(body);
            if (reader.u32() != 1)
                throw std::runtime_error("unsupported supplementary proof envelope version");
            ProofEnvelope out;
            out.experiment = reader.string(64);
            out.scheme = reader.string(64);
            out.scheme_id = reader.string(256);
            out.statement_sha256 = reader.string(64);
            out.inventory_sha256 = reader.string(64);
            out.security_budget_sha256 = reader.string(64);
            const auto size = reader.u64();
            if (size > kMaxProofBytes || size > std::numeric_limits<std::size_t>::max())
                throw std::runtime_error("supplementary proof payload exceeds its codec bound");
            out.native_proof_bytes = reader.bytes(static_cast<std::size_t>(size));
            if (!reader.done())
                throw std::runtime_error("supplementary proof envelope has trailing bytes");
            return out;
        }

        void bind_transcript(crypto::Transcript &transcript, const Envelope &envelope)
        {
            const auto &s = envelope.statement;
            transcript.absorb_text("supplementary:experiment", to_string(envelope.experiment));
            transcript.absorb_text("supplementary:scheme", to_string(envelope.scheme));
            transcript.absorb_text("supplementary:scheme_id", envelope.scheme_id);
            transcript.absorb_text("supplementary:statement_sha256", envelope.statement_sha256);
            transcript.absorb_text("supplementary:inventory_sha256", envelope.inventory_sha256);
            transcript.absorb_text("supplementary:security_budget_sha256", envelope.security_budget_sha256);
            transcript.absorb_text("supplementary:mechanism_schema_id", s.mechanism_schema_id);
            transcript.absorb_text("supplementary:native_security_ledger_sha256", s.security_budget_ledger_sha256);
            transcript.absorb_text("supplementary:pair_input_commitment_sha256", s.pair_input_commitment_sha256);
            transcript.absorb_text("supplementary:source_relation_sha256", envelope.source_relation_sha256);
            transcript.absorb_text("supplementary:source_score_sha256", envelope.source_score_sha256);
            transcript.absorb_text("supplementary:real_input_bundle_sha256", s.real_input_bundle_sha256);
            transcript.absorb_text("supplementary:real_input_metadata_sha256", s.real_input_metadata_sha256);
            transcript.absorb_text("supplementary:dataset", s.dataset_id);
            transcript.absorb_scalar("supplementary:nodes", Field(static_cast<std::uint64_t>(s.nodes)));
            transcript.absorb_scalar("supplementary:edges", Field(static_cast<std::uint64_t>(s.edges)));
            transcript.absorb_scalar("supplementary:graphs", Field(static_cast<std::uint64_t>(s.graphs)));
            transcript.absorb_scalar("supplementary:width", Field(static_cast<std::uint64_t>(s.width)));
            transcript.absorb_scalar("supplementary:source_layer", Field(static_cast<std::uint64_t>(s.source_layer)));
            transcript.absorb_scalar("supplementary:source_head", Field(static_cast<std::uint64_t>(s.source_head)));
            transcript.absorb_scalar("supplementary:formal_head_width", Field(static_cast<std::uint64_t>(s.formal_head_width)));
            transcript.absorb_text("supplementary:srs_id", s.srs_id);
            transcript.absorb_text("supplementary:srs_manifest_sha256", s.srs_manifest_sha256);
            transcript.absorb_text("supplementary:parent_protocol_schema_id", s.parent_protocol_schema_id);
            for (std::size_t i = 0; i < s.node_ptr.size(); ++i)
                transcript.absorb_scalar("supplementary:node_ptr:" + std::to_string(i), Field(s.node_ptr[i]));
            for (std::size_t i = 0; i < s.edge_ptr.size(); ++i)
                transcript.absorb_scalar("supplementary:edge_ptr:" + std::to_string(i), Field(s.edge_ptr[i]));
            for (std::size_t i = 0; i < s.topology.size(); ++i)
            {
                transcript.absorb_scalar("supplementary:edge_graph:" + std::to_string(i), Field(s.topology[i].graph));
                transcript.absorb_scalar("supplementary:edge_src:" + std::to_string(i), Field(s.topology[i].src));
                transcript.absorb_scalar("supplementary:edge_dst:" + std::to_string(i), Field(s.topology[i].dst));
            }
        }

        std::vector<std::size_t> metadata_component_ids(const std::string &metadata)
        {
            constexpr std::string_view begin_marker = "\"selected_components\":[";
            constexpr std::string_view end_marker = "],\"node_ptr\":[";
            const auto begin = metadata.find(begin_marker);
            const auto end = begin == std::string::npos ? std::string::npos : metadata.find(end_marker, begin + begin_marker.size());
            require(begin != std::string::npos && end != std::string::npos,
                    "real input metadata has no selected component and boundary section");
            std::vector<std::size_t> ids;
            auto pos = begin + begin_marker.size();
            while (pos < end)
            {
                constexpr std::string_view id_marker = "\"canonical_id\":";
                const auto id_pos = metadata.find(id_marker, pos);
                if (id_pos == std::string::npos || id_pos >= end)
                    break;
                const auto value_pos = id_pos + id_marker.size();
                const auto value_end = metadata.find_first_not_of("0123456789", value_pos);
                require(value_end != value_pos && value_end != std::string::npos && value_end <= end,
                        "real input metadata has an invalid component id");
                std::size_t value = 0;
                const auto parsed = std::from_chars(metadata.data() + value_pos, metadata.data() + value_end, value);
                require(parsed.ec == std::errc{} && parsed.ptr == metadata.data() + value_end,
                        "real input metadata component id overflows size_t");
                ids.push_back(value);
                pos = value_end;
            }
            return ids;
        }

        std::vector<std::size_t> expected_component_ids(const std::string &dataset, std::size_t graphs)
        {
            if (dataset == "ppi")
                require(graphs == 295,
                        "formal PPI must include all 295 canonical graph components; a single-component input is nonformal");
            else
                require(mechanism::internal::valid_real_graph_count(dataset, graphs) && graphs == 1,
                        "real input does not include its complete registered graph/component selection");
            if (dataset != "ppi")
                return {0};
            std::vector<std::size_t> ids(graphs);
            for (std::size_t i = 0; i < graphs; ++i)
                ids[i] = i;
            return ids;
        }

        std::string metadata_pointer_array(std::string_view name, const std::vector<std::size_t> &values)
        {
            std::string out = "\"" + std::string(name) + "\":[";
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                if (i != 0)
                    out.push_back(',');
                out += std::to_string(values[i]);
            }
            out.push_back(']');
            return out;
        }

        std::string json_escape(std::string_view value)
        {
            std::string out;
            for (const unsigned char byte : value)
            {
                switch (byte)
                {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default: out.push_back(static_cast<char>(byte));
                }
            }
            return out;
        }

        void validate_real_metadata(RealMechanismInput &input, const std::filesystem::path &bundle_path,
                                    const std::filesystem::path &metadata_path)
        {
            const auto metadata = mechanism::internal::read_text_file(metadata_path, 64U << 20U);
            input.metadata_sha256 = mechanism::internal::sha256_hex(metadata);
            const auto *catalog = mechanism::internal::registered_real_dataset_catalog(input.dataset);
            require(catalog != nullptr, "real input dataset is outside the registered formal catalog");
            const auto &w = input.witness;
            const auto bundle_absolute = std::filesystem::absolute(bundle_path).string();
            const auto checkpoint_marker = metadata.find("\"checkpoint_bundle\":{\"path\":");
            const auto checkpoint_hash_marker = checkpoint_marker == std::string::npos ? std::string::npos :
                metadata.find("\"sha256\":\"" + input.checkpoint_bundle_sha256 + "\",\"files\":", checkpoint_marker);
            const auto expected_srs = std::string(catalog->srs_id);
            const auto expected_coefficients = 2U * catalog->edge_domain_size + 14U;
            require(metadata.find("\"schema\":\"zkgat_real_mechanism_input_v1\"") != std::string::npos &&
                        metadata.find("\"dataset\":\"" + input.dataset + "\"") != std::string::npos &&
                        metadata.find("\"input_preprocess_id\":\"" + input.input_preprocess_id + "\"") != std::string::npos &&
                        input.input_preprocess_id == catalog->input_preprocess_id &&
                        metadata.find("\"model_arch_id\":\"" + input.model_arch_id + "\"") != std::string::npos &&
                        metadata.find("\"model_param_id\":\"" + input.model_param_id + "\"") != std::string::npos &&
                        metadata.find("\"quant_cfg_id\":\"" + input.quant_cfg_id + "\"") != std::string::npos &&
                        metadata.find("\"static_table_id\":\"" + input.static_table_id + "\"") != std::string::npos &&
                        metadata.find("\"bundle\":{\"path\":\"" + json_escape(bundle_absolute) + "\",\"sha256\":\"" + input.bundle_sha256 + "\"}") != std::string::npos &&
                        checkpoint_hash_marker != std::string::npos &&
                        metadata.find("\"witness_sha256\":\"" + input.witness_sha256 + "\"") != std::string::npos &&
                        metadata.find("\"source_manifest_sha256\":\"" + input.source_manifest_sha256 + "\"") != std::string::npos &&
                        metadata.find("\"config_sha256\":\"" + input.config_sha256 + "\"") != std::string::npos &&
                        metadata.find("\"layer\":0,\"head\":0,\"formal_head_width\":8") != std::string::npos &&
                        metadata.find("\"actual\":{\"N\":" + std::to_string(w.node_count) + ",\"E\":" +
                                      std::to_string(w.edge_count) + ",\"G\":" + std::to_string(w.node_ptr.size() - 1) + "}") != std::string::npos &&
                        metadata_component_ids(metadata) == expected_component_ids(input.dataset, w.node_ptr.size() - 1) &&
                        metadata.find(metadata_pointer_array("node_ptr", w.node_ptr)) != std::string::npos &&
                        metadata.find(metadata_pointer_array("edge_ptr", w.edge_ptr)) != std::string::npos &&
                        metadata.find("\"srs_expectation\":{\"dataset_id\":\"" + input.dataset + "\",\"srs_id\":\"" +
                                      expected_srs + "\",\"n_domain\":" + std::to_string(catalog->node_domain_size) +
                                      ",\"e_domain\":" + std::to_string(catalog->edge_domain_size) +
                                      ",\"required_coefficient_count\":" + std::to_string(expected_coefficients) + "}") != std::string::npos,
                    "real input metadata does not match the bundle, model, full graph boundaries, and registered SRS");
        }

        void compare_prepared_witness_with_canonical_extraction(const RealMechanismInput &input,
                                                                 const protocol::Layer0Head0MechanismWitness &extracted)
        {
            const auto &prepared = input.witness;
            require(extracted.node_count == prepared.node_count && extracted.edge_count == prepared.edge_count &&
                        extracted.width == prepared.width && extracted.node_ptr == prepared.node_ptr &&
                        extracted.edge_ptr == prepared.edge_ptr && extracted.edge_src_indices == prepared.edge_src_indices &&
                        extracted.edge_dst_indices == prepared.edge_dst_indices,
                    "canonical score extractor graph boundaries/topology differ from the prepared bundle");
            require(extracted.h_prime_raw == prepared.h_prime_raw && extracted.h_prime == prepared.h_prime &&
                        extracted.u_raw == prepared.u_raw && extracted.u == prepared.u &&
                        extracted.sum_raw == prepared.sum_raw && extracted.sum == prepared.sum &&
                        extracted.alpha == prepared.alpha && extracted.weighted_edge_features == prepared.weighted_edge_features &&
                        extracted.aggregate_pre_activation == prepared.aggregate_pre_activation,
                    "canonical score extractor H-prime or derived witness differs from the prepared bundle");
            require(extracted.e_src_raw.size() == prepared.node_count && extracted.e_src.size() == prepared.node_count,
                    "canonical score extractor did not return one source-score value per node");
            if (!prepared.e_src_raw.empty())
                require(extracted.e_src_raw == prepared.e_src_raw,
                        "canonical score extractor e_src integers differ from the prepared bundle");
            if (!prepared.e_src.empty())
                require(extracted.e_src == prepared.e_src,
                        "canonical score extractor e_src fields differ from the prepared bundle");
            require(extracted.s_input == prepared.s_input && extracted.s_w_hidden == prepared.s_w_hidden &&
                        extracted.s_h_prime == prepared.s_h_prime && extracted.s_a_src_hidden == prepared.s_a_src_hidden &&
                        extracted.s_a_dst_hidden == prepared.s_a_dst_hidden && extracted.s_delta == prepared.s_delta &&
                        extracted.s_exp == prepared.s_exp && extracted.s_agg_pre == prepared.s_agg_pre,
                    "canonical score extractor quantization scales differ from the prepared bundle");
        }

        ScoreSourceSidecar produce_score_source(const ScoreSourceOptions &options)
        {
            require(!options.dataset_id.empty() && !options.config_path.empty() && !options.real_input_path.empty() &&
                        !options.real_input_metadata_path.empty() && !options.output_path.empty() && !options.receipt_out.empty(),
                    "prepare-score-source requires dataset, config, real input, metadata, output, and receipt paths");
            for (const auto *path : {&options.config_path, &options.real_input_path, &options.real_input_metadata_path})
                require(std::filesystem::is_regular_file(*path) && !std::filesystem::is_symlink(*path),
                        "canonical score source inputs must be regular non-symlink files");

            auto input = mechanism::internal::read_real_mechanism_input(options.real_input_path);
            validate_real_metadata(input, options.real_input_path, options.real_input_metadata_path);
            require(input.dataset == options.dataset_id, "canonical score source dataset does not match the prepared bundle");
            const auto config_bytes = mechanism::internal::read_text_file(options.config_path, 4U << 20U);
            const auto config_sha = mechanism::internal::sha256_hex(config_bytes);
            require(config_sha == input.config_sha256,
                    "canonical score source config digest differs from the prepared real-input bundle");
            auto config = util::load_config(options.config_path.string());
            require(config.dataset == input.dataset && !config.auto_prepare_dataset,
                    "canonical score source requires the exact prepared dataset config with auto preparation disabled");
            require(config.input_preprocess_id == input.input_preprocess_id && config.model_arch_id == input.model_arch_id &&
                        config.model_param_id == input.model_param_id && config.quant_cfg_id == input.quant_cfg_id &&
                        config.static_table_id == input.static_table_id,
                    "canonical score source config identities differ from the prepared bundle");
            const auto project_root = std::filesystem::path(config.project_root);
            config.data_root = resolve_under_project_root(project_root, config.data_root).string();
            config.cache_root = resolve_under_project_root(project_root, config.cache_root).string();
            config.checkpoint_bundle = resolve_under_project_root(project_root, config.checkpoint_bundle).string();
            require(checkpoint_directory_sha256(config.checkpoint_bundle) == input.checkpoint_bundle_sha256,
                    "canonical score source checkpoint files differ from the prepared bundle checkpoint digest");

            const auto metadata = mechanism::internal::read_text_file(options.real_input_metadata_path, 64U << 20U);
            const auto selected_components = metadata_component_ids(metadata);
            require(selected_components == expected_component_ids(input.dataset, input.witness.node_ptr.size() - 1),
                    "canonical score source metadata does not select the complete canonical graph scope");
            auto dataset = data::load_dataset(config);
            auto local = data::normalize_graph_input(dataset, config, selected_components);
            data::validate_input_feature_views(dataset, local, config.quantization.s_input, config.input_preprocess_id);
            auto model = model::load_checkpoint_bundle_parameters(config.checkpoint_bundle);
            require(model.model_arch_id == input.model_arch_id && model.model_param_id == input.model_param_id &&
                        model.input_preprocess_id == input.input_preprocess_id && model.quant_cfg_id == input.quant_cfg_id &&
                        model.static_table_id == input.static_table_id &&
                        model.quantization_scale_chain == config.quantization.canonical_serialization(),
                    "canonical score source checkpoint identities differ from the prepared bundle");

            protocol::ProtocolContext context;
            context.config = config;
            context.dataset = std::move(dataset);
            context.local = std::move(local);
            context.model = std::move(model);
            const protocol::CanonicalStaticTableShapeInputs table_inputs{
                .range_bits = config.range_bits,
                .quantization = config.quantization,
                .batching_rule = config.batching_rule,
                .dataset_num_nodes = context.dataset.num_nodes,
                .dataset_num_features = context.dataset.num_features,
                .local_num_nodes = context.local.num_nodes,
                .local_edge_count = context.local.edges.size(),
            };
            context.tables = protocol::build_canonical_static_tables(table_inputs);
            const auto extracted = protocol::extract_layer0_head0_mechanism_witness(context);
            compare_prepared_witness_with_canonical_extraction(input, extracted);

            ScoreSourceSidecar sidecar;
            sidecar.dataset = input.dataset;
            sidecar.input_preprocess_id = input.input_preprocess_id;
            sidecar.model_arch_id = input.model_arch_id;
            sidecar.model_param_id = input.model_param_id;
            sidecar.quant_cfg_id = input.quant_cfg_id;
            sidecar.static_table_id = input.static_table_id;
            sidecar.config_sha256 = input.config_sha256;
            sidecar.checkpoint_bundle_sha256 = input.checkpoint_bundle_sha256;
            sidecar.source_manifest_sha256 = input.source_manifest_sha256;
            sidecar.input_bundle_sha256 = input.bundle_sha256;
            sidecar.input_metadata_sha256 = input.metadata_sha256;
            sidecar.input_witness_sha256 = input.witness_sha256;
            sidecar.pointer_topology_sha256 = canonical_pointer_topology_sha256(input);
            sidecar.h_prime_sha256 = canonical_h_prime_sha256(input);
            sidecar.source_score_sha256 = canonical_source_score_sha256(input, extracted.e_src_raw);
            sidecar.score_array_sha256 = canonical_score_array_sha256(extracted.e_src_raw);
            sidecar.nodes = input.witness.node_count;
            sidecar.edges = input.witness.edge_count;
            sidecar.graphs = input.witness.node_ptr.size() - 1;
            sidecar.width = input.witness.width;
            sidecar.node_ptr = input.witness.node_ptr;
            sidecar.edge_ptr = input.witness.edge_ptr;
            sidecar.scores = extracted.e_src_raw;
            require(sidecar.nodes == sidecar.scores.size() && sidecar.width == 8,
                    "canonical score source extractor returned an invalid full-width score array");
            return sidecar;
        }

        ScoreSourceSidecar load_score_source_sidecar(const std::filesystem::path &path,
                                                      RealMechanismInput &input,
                                                      std::string &file_sha256)
        {
            require(std::filesystem::is_regular_file(path) && !std::filesystem::is_symlink(path),
                    "canonical score source sidecar must be a regular non-symlink file");
            const auto bytes = mechanism::internal::read_binary_file(path.string(), 64U << 20U);
            file_sha256 = mechanism::internal::sha256_hex(
                std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
            auto sidecar = decode_score_source_sidecar(bytes);
            const auto &w = input.witness;
            require(sidecar.dataset == input.dataset && sidecar.input_preprocess_id == input.input_preprocess_id &&
                        sidecar.model_arch_id == input.model_arch_id && sidecar.model_param_id == input.model_param_id &&
                        sidecar.quant_cfg_id == input.quant_cfg_id && sidecar.static_table_id == input.static_table_id &&
                        sidecar.config_sha256 == input.config_sha256 &&
                        sidecar.checkpoint_bundle_sha256 == input.checkpoint_bundle_sha256 &&
                        sidecar.source_manifest_sha256 == input.source_manifest_sha256 &&
                        sidecar.input_bundle_sha256 == input.bundle_sha256 &&
                        sidecar.input_metadata_sha256 == input.metadata_sha256 &&
                        sidecar.input_witness_sha256 == input.witness_sha256 &&
                        sidecar.nodes == w.node_count && sidecar.edges == w.edge_count &&
                        sidecar.graphs == w.node_ptr.size() - 1 && sidecar.width == w.width &&
                        sidecar.node_ptr == w.node_ptr && sidecar.edge_ptr == w.edge_ptr &&
                        sidecar.pointer_topology_sha256 == canonical_pointer_topology_sha256(input) &&
                        sidecar.h_prime_sha256 == canonical_h_prime_sha256(input) && sidecar.scores.size() == w.node_count,
                    "canonical score source sidecar is not bound to the exact real-input bundle, metadata, checkpoint, H-prime, and topology");
            if (!w.e_src_raw.empty())
                require(w.e_src_raw == sidecar.scores,
                        "canonical score source sidecar differs from an existing prepared e_src integer array");
            if (!w.e_src.empty())
            {
                require(w.e_src.size() == sidecar.scores.size(),
                        "canonical score source field array has an invalid length");
                for (std::size_t i = 0; i < w.e_src.size(); ++i)
                    require(w.e_src[i] == Field::from_signed(sidecar.scores[i]),
                            "canonical score source sidecar integer differs from its prepared field value");
            }
            input.witness.e_src_raw = sidecar.scores;
            input.witness.e_src.resize(sidecar.scores.size());
            for (std::size_t i = 0; i < sidecar.scores.size(); ++i)
                input.witness.e_src[i] = Field::from_signed(sidecar.scores[i]);
            require(canonical_score_array_sha256(sidecar.scores) == sidecar.score_array_sha256 &&
                        canonical_source_score_sha256(input) == sidecar.source_score_sha256,
                    "canonical score source sidecar values or source-score digest are inconsistent");
            return sidecar;
        }

        void validate_topology(const PublicStatement &s)
        {
            require(s.nodes > 0 && s.edges >= s.nodes && s.graphs > 0 && s.graphs <= s.nodes && s.width == 8 &&
                        s.node_domain_size > s.nodes && s.edge_domain_size > s.edges &&
                        s.node_ptr.size() == s.graphs + 1 && s.edge_ptr.size() == s.graphs + 1 && s.topology.size() == s.edges,
                    "supplementary statement has an illegal workload or topology shape");
            require(s.node_ptr.front() == 0 && s.node_ptr.back() == s.nodes && s.edge_ptr.front() == 0 && s.edge_ptr.back() == s.edges,
                    "supplementary statement has invalid graph boundary endpoints");
            std::vector<std::size_t> indegree(s.nodes, 0);
            std::vector<bool> self_edge(s.nodes, false);
            std::set<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>> unique_edges;
            std::pair<std::uint64_t, std::uint64_t> previous{0, 0};
            for (std::size_t graph = 0; graph < s.graphs; ++graph)
            {
                require(s.node_ptr[graph] < s.node_ptr[graph + 1] && s.edge_ptr[graph] < s.edge_ptr[graph + 1],
                        "supplementary statement contains an empty graph boundary");
                for (std::size_t e = s.edge_ptr[graph]; e < s.edge_ptr[graph + 1]; ++e)
                    require(s.topology[e].graph == graph, "supplementary edge pointer slice disagrees with graph identity");
            }
            for (std::size_t i = 0; i < s.topology.size(); ++i)
            {
                const auto &edge = s.topology[i];
                require(edge.graph < s.graphs && edge.src >= s.node_ptr[edge.graph] && edge.src < s.node_ptr[edge.graph + 1] &&
                            edge.dst >= s.node_ptr[edge.graph] && edge.dst < s.node_ptr[edge.graph + 1],
                        "supplementary topology contains a cross-graph or out-of-range edge");
                const auto current = std::pair{edge.graph, edge.dst};
                require(i == 0 || previous <= current, "supplementary topology is not sorted by graph and destination");
                previous = current;
                require(unique_edges.emplace(edge.graph, edge.src, edge.dst).second, "supplementary topology contains a duplicate edge");
                ++indegree[static_cast<std::size_t>(edge.dst)];
                if (edge.src == edge.dst)
                    self_edge[static_cast<std::size_t>(edge.dst)] = true;
            }
            for (std::size_t node = 0; node < s.nodes; ++node)
                require(indegree[node] > 0 && self_edge[node],
                        "supplementary topology must authenticate every target and its self-edge");
        }

        void validate_scheme_scope(const PublicStatement &s, Experiment experiment, Scheme scheme)
        {
            if (experiment == Experiment::Lookup)
            {
                require(scheme == Scheme::DirectLookup || scheme == Scheme::MultiColumnLookup || scheme == Scheme::FeatureFolding,
                        "lookup experiment selected a non-lookup scheme");
                require(s.mechanism == Mechanism::FeatureFolding && s.width == 8 &&
                            s.variant == (scheme == Scheme::FeatureFolding ? Variant::Original : Variant::Control),
                        "lookup statement mechanism, d=8 width, or variant does not match its scheme");
            }
            else
            {
                require(scheme == Scheme::IndependentVerification || scheme == Scheme::IndependentBatchedKzg ||
                            scheme == Scheme::SharedNeighborhood,
                        "neighborhood experiment selected a non-neighborhood scheme");
                require(s.mechanism == Mechanism::SharedNeighborhood && s.width == 8 &&
                            s.variant == (scheme == Scheme::SharedNeighborhood ? Variant::Original : Variant::Control),
                        "neighborhood statement mechanism, d=8 width, or variant does not match its scheme");
            }
            require(s.source_layer == 0 && s.source_head == 0 && s.formal_head_width == 8,
                    "supplementary statement must bind layer 0, head 0, and formal width 8");
            require(!s.dataset_id.empty() && s.dataset_id != "synthetic" &&
                        mechanism::internal::valid_real_graph_count(s.dataset_id, s.graphs),
                    "formal supplementary statement must use the complete registered real dataset selection");
            if (s.dataset_id == "ppi")
                require(s.graphs == 295 && s.nodes == 56944 && s.edges == 850576 &&
                            s.node_ptr.size() == 296 && s.edge_ptr.size() == 296,
                        "formal PPI supplementary proof requires all 295 components with N=56944 and E=850576");
            validate_topology(s);
        }

        void validate_statement_key(const PublicStatement &s, const crypto::KZGKeyPair &key,
                                    Experiment experiment, Scheme scheme)
        {
            validate_scheme_scope(s, experiment, scheme);
            const auto *catalog = mechanism::internal::registered_real_dataset_catalog(s.dataset_id);
            require(catalog != nullptr && s.input_preprocess_id == catalog->input_preprocess_id &&
                        s.node_domain == "N" && s.edge_domain == "edge" &&
                        s.node_domain_size == catalog->node_domain_size && s.edge_domain_size == catalog->edge_domain_size,
                    "supplementary statement domain or preprocessing identity differs from the registered dataset catalog");
            require(s.srs_id == key.manifest.srs_id && s.srs_manifest_sha256 == key.manifest.manifest_hash &&
                        s.parent_protocol_schema_id == key.manifest.protocol_schema_id &&
                        s.parent_srs_degree_bound == key.manifest.kzg_assumption_degree_bound &&
                        key.manifest.domain_sizes.at("N") == s.node_domain_size &&
                        key.manifest.domain_sizes.at("edge") == s.edge_domain_size,
                    "supplementary statement is not bound to the loaded authenticated SRS and domains");
            require(key.manifest.kzg_assumption_profile_id == "shifted_kzg_divisibility" &&
                        key.manifest.kzg_assumption_security_bits >= 128 &&
                        key.pk.degree_bound >= 2U * s.edge_domain_size + 14U &&
                        key.vk.degree_bound >= 2U * s.edge_domain_size + 14U,
                    "authenticated SRS does not cover the supplementary proof degree envelope");
            require(s.security_budget_ledger_sha256 == mechanism::internal::compute_security_budget_ledger_sha256(s) &&
                        s.mechanism_schema_id == mechanism::internal::compute_mechanism_schema_id(s),
                    "native statement schema/security ledger digest mismatch");
        }

        crypto::KZGKeyPair load_key(const std::filesystem::path &srs_path, const PublicStatement &s)
        {
            require(s.edge_domain_size <= (std::numeric_limits<std::size_t>::max() - 14U) / 2U,
                    "supplementary SRS coefficient count overflows size_t");
            return crypto::KZG::load_keys_for_domains(srs_path.string(), "trusted_srs", s.srs_id,
                                                       {{"N", s.node_domain_size}, {"edge", s.edge_domain_size}},
                                                       2U * s.edge_domain_size + 14U);
        }

        PublicStatement make_statement(const RunOptions &options, const crypto::KZGKeyPair &key,
                                       const RealMechanismInput &input, const std::string &source_relation_sha256,
                                       const std::string &source_score_sha256)
        {
            const auto &w = input.witness;
            const auto *catalog = mechanism::internal::registered_real_dataset_catalog(input.dataset);
            require(catalog != nullptr && input.dataset == options.dataset_id &&
                        mechanism::internal::valid_real_graph_count(input.dataset, w.node_ptr.size() - 1),
                    "prepared real input dataset or component count differs from the requested formal cell");
            require(key.manifest.srs_id == catalog->srs_id && key.manifest.domain_sizes.at("N") == catalog->node_domain_size &&
                        key.manifest.domain_sizes.at("edge") == catalog->edge_domain_size,
                    "loaded trusted SRS identity/domains differ from the registered real dataset");
            PublicStatement s;
            s.dataset_id = input.dataset;
            s.input_preprocess_id = input.input_preprocess_id;
            s.real_input_bundle_sha256 = input.bundle_sha256;
            s.real_input_witness_sha256 = input.witness_sha256;
            s.real_input_metadata_sha256 = input.metadata_sha256;
            s.checkpoint_bundle_sha256 = input.checkpoint_bundle_sha256;
            s.input_source_manifest_sha256 = input.source_manifest_sha256;
            s.source_layer = 0;
            s.source_head = 0;
            s.formal_head_width = 8;
            s.mechanism = options.experiment == Experiment::Lookup ? Mechanism::FeatureFolding : Mechanism::SharedNeighborhood;
            s.variant = options.scheme == Scheme::FeatureFolding || options.scheme == Scheme::SharedNeighborhood ? Variant::Original : Variant::Control;
            s.nodes = w.node_count;
            s.edges = w.edge_count;
            s.width = 8;
            s.graphs = w.node_ptr.size() - 1;
            s.seed = 0;
            s.node_ptr.assign(w.node_ptr.begin(), w.node_ptr.end());
            s.edge_ptr.assign(w.edge_ptr.begin(), w.edge_ptr.end());
            s.topology.reserve(w.edge_count);
            for (std::size_t graph = 0; graph < s.graphs; ++graph)
                for (std::size_t edge = s.edge_ptr[graph]; edge < s.edge_ptr[graph + 1]; ++edge)
                    s.topology.push_back(Edge{graph, w.edge_src_indices.at(edge), w.edge_dst_indices.at(edge)});
            s.srs_id = key.manifest.srs_id;
            s.srs_manifest_sha256 = key.manifest.manifest_hash;
            s.parent_protocol_schema_id = key.manifest.protocol_schema_id;
            s.parent_srs_degree_bound = key.manifest.kzg_assumption_degree_bound;
            s.node_domain = "N";
            s.node_domain_size = key.manifest.domain_sizes.at("N");
            s.edge_domain = "edge";
            s.edge_domain_size = key.manifest.domain_sizes.at("edge");
            s.pair_input_commitment_sha256 =
                supplementary_relation_sha256(source_relation_sha256, source_score_sha256, input.bundle_sha256);
            s.security_budget_ledger_sha256 = mechanism::internal::compute_security_budget_ledger_sha256(s);
            s.mechanism_schema_id = mechanism::internal::compute_mechanism_schema_id(s);
            return s;
        }

        Inventory validate_proof_inventory(const MechanismProof &proof, const Envelope &envelope)
        {
            const auto expected = inventory_for(envelope.statement, envelope.experiment, envelope.scheme);
            require(proof.commitments.size() == expected.commitments.size(),
                    "supplementary proof omitted or added commitment objects");
            require(proof.opening_groups.size() == expected.openings.size(),
                    "supplementary proof omitted or added point-opening groups");
            std::set<std::string> commitment_labels;
            for (std::size_t i = 0; i < expected.commitments.size(); ++i)
            {
                require(proof.commitments[i].label == expected.commitments[i],
                        "supplementary proof commitment label/order differs from the canonical scheme inventory");
                require(commitment_labels.insert(proof.commitments[i].label).second,
                        "supplementary proof contains duplicate commitment labels");
            }
            std::set<std::string> group_labels;
            for (std::size_t i = 0; i < expected.openings.size(); ++i)
            {
                const auto &want = expected.openings[i];
                const auto &actual = proof.opening_groups[i];
                require(actual.label == want.label && actual.commitment_labels == want.members &&
                            actual.values.size() == want.members.size(),
                        "supplementary proof opening label/member/value order differs from its scheme inventory");
                require(group_labels.insert(actual.label).second,
                        "supplementary proof contains duplicate opening group labels");
            }
            return expected;
        }

        void initialize_proof_metadata(const Envelope &envelope, MechanismProof &proof)
        {
            const auto &s = envelope.statement;
            proof.mechanism = s.mechanism;
            proof.variant = s.variant;
            proof.statement_sha256 = envelope.statement_sha256;
            proof.srs_id = s.srs_id;
            proof.srs_manifest_sha256 = s.srs_manifest_sha256;
            proof.parent_protocol_schema_id = s.parent_protocol_schema_id;
            proof.mechanism_schema_id = s.mechanism_schema_id;
            proof.security_budget_ledger_sha256 = s.security_budget_ledger_sha256;
        }

        void validate_proof_metadata(const MechanismProof &proof, const Envelope &envelope)
        {
            const auto &s = envelope.statement;
            require(proof.mechanism == s.mechanism && proof.variant == s.variant &&
                        proof.statement_sha256 == envelope.statement_sha256 && proof.srs_id == s.srs_id &&
                        proof.srs_manifest_sha256 == s.srs_manifest_sha256 &&
                        proof.parent_protocol_schema_id == s.parent_protocol_schema_id &&
                        proof.mechanism_schema_id == s.mechanism_schema_id &&
                        proof.security_budget_ledger_sha256 == s.security_budget_ledger_sha256,
                    "supplementary proof metadata does not bind the exact statement, scheme, schema, and SRS");
        }

        void configure_backend(const std::string &backend, int device, bool verifier)
        {
            require(backend == "cpu" || backend == "cuda", "supplementary backend must be cpu or cuda");
            auto options = util::route2_options();
            options.cuda_field_hotspots = backend == "cuda" && !verifier;
            options.cuda_trace_hotspots = false;
            options.cuda_force_ntt_for_mechanism = backend == "cuda" && !verifier;
            util::set_route2_options(options);
            if (backend == "cpu" || verifier)
                return;
#if GATZK_ENABLE_CUDA_BACKEND
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || device < 0 || device >= count || cudaSetDevice(device) != cudaSuccess)
                throw std::runtime_error("requested supplementary CUDA device is unavailable");
#else
            (void)device;
            throw std::runtime_error("CUDA proving requested from a CPU-only build");
#endif
        }

        bool is_within(const std::filesystem::path &candidate, const std::filesystem::path &root)
        {
            const auto relative = candidate.lexically_relative(root);
            if (relative.empty() || relative == ".")
                return false;
            return *relative.begin() != "..";
        }

        std::filesystem::path supplementary_output_root()
        {
            auto source = std::filesystem::path(__FILE__);
            if (source.is_relative())
                source = std::filesystem::current_path() / source;
            source = std::filesystem::weakly_canonical(source);
            return std::filesystem::weakly_canonical(source.parent_path().parent_path());
        }

        std::filesystem::path canonical_output_path(const std::filesystem::path &path)
        {
            const auto absolute = path.is_absolute() ? path : std::filesystem::current_path() / path;
            return std::filesystem::weakly_canonical(absolute);
        }

        void validate_paths(const RunOptions &options)
        {
            require(!options.real_input_path.empty() && !options.real_input_metadata_path.empty(),
                    "formal supplementary proving requires a canonical real-input bundle and metadata");
            require(!options.srs_path.empty() && !options.proof_out.empty() && !options.statement_out.empty() && !options.receipt_out.empty(),
                    "supplementary proving requires SRS, proof, statement, and receipt paths");
            require(std::filesystem::is_regular_file(options.real_input_path) && !std::filesystem::is_symlink(options.real_input_path) &&
                        std::filesystem::is_regular_file(options.real_input_metadata_path) && !std::filesystem::is_symlink(options.real_input_metadata_path),
                    "supplementary real-input bundle and metadata must be regular non-symlink files");
            const auto root = supplementary_output_root();
            const auto proof = canonical_output_path(options.proof_out);
            const auto statement = canonical_output_path(options.statement_out);
            const auto receipt = canonical_output_path(options.receipt_out);
            const auto score_source = canonical_output_path(options.score_source_path);
            require(is_within(proof, root) && is_within(statement, root) && is_within(receipt, root),
                    "supplementary proof, statement, and receipt outputs must remain inside src/supplementary_experiments");
            require(is_within(score_source, root) && std::filesystem::is_regular_file(score_source) &&
                        !std::filesystem::is_symlink(score_source),
                    "canonical score source must be a regular non-symlink file inside src/supplementary_experiments");
            require(proof != statement && proof != receipt && statement != receipt,
                    "supplementary proof, statement, and receipt outputs must use distinct paths");
            require(score_source != proof && score_source != statement && score_source != receipt,
                    "canonical score source must not be overwritten by proof outputs");
        }

        void validate_verify_receipt_path(const VerifyOptions &options)
        {
            const auto root = supplementary_output_root();
            const auto receipt = canonical_output_path(options.receipt_out);
            require(is_within(receipt, root),
                    "supplementary verification receipt must remain inside src/supplementary_experiments");
            const auto proof = canonical_output_path(options.proof_path);
            const auto statement = canonical_output_path(options.statement_path);
            require(receipt != proof && receipt != statement,
                    "supplementary verification receipt must not overwrite its proof or statement");
        }

        std::string prove_receipt_json(const RunOptions &options, const Envelope &envelope,
                                       const std::vector<std::uint8_t> &proof_bytes, double commitment_ms,
                                       double prove_ms, bool actual_cuda)
        {
            const auto &s = envelope.statement;
            const auto proof_sha = mechanism::internal::sha256_hex(
                std::string_view(reinterpret_cast<const char *>(proof_bytes.data()), proof_bytes.size()));
            return "{\"format\":\"zkgat_supplementary_prove_receipt_v1\",\"experiment\":" +
                   json_string(to_string(options.experiment)) + ",\"scheme\":" + json_string(to_string(options.scheme)) +
                   ",\"scheme_id\":" + json_string(envelope.scheme_id) + ",\"dataset\":" + json_string(s.dataset_id) +
                   ",\"status\":\"proof_generated\",\"real_input\":true,\"backend\":" + json_string(options.backend) +
                   ",\"actual_cuda\":" + (actual_cuda ? "true" : "false") +
                   ",\"commitment_time_ms\":" + std::to_string(commitment_ms) +
                   ",\"prove_time_ms\":" + std::to_string(prove_ms) +
                   ",\"proof_size_bytes\":" + std::to_string(proof_bytes.size()) +
                   ",\"proof_sha256\":" + json_string(proof_sha) +
                   ",\"statement_sha256\":" + json_string(envelope.statement_sha256) +
                   ",\"inventory_sha256\":" + json_string(envelope.inventory_sha256) +
                   ",\"security_budget_sha256\":" + json_string(envelope.security_budget_sha256) +
                   ",\"commitment_count\":" + std::to_string(envelope.inventory.commitments.size()) +
                   ",\"opening_group_count\":" + std::to_string(envelope.inventory.openings.size()) +
                   ",\"opening_fold_degree_sum\":" + std::to_string(envelope.inventory.fold_degree_sum) +
                   ",\"fiat_shamir_challenge_count\":" + std::to_string(envelope.inventory.challenge_labels.size()) +
                   ",\"nodes\":" + std::to_string(s.nodes) + ",\"edges\":" + std::to_string(s.edges) +
                   ",\"graphs\":" + std::to_string(s.graphs) + ",\"width\":" + std::to_string(s.width) +
                   ",\"layer\":0,\"head\":0,\"formal_head_width\":8,\"srs_id\":" + json_string(s.srs_id) +
                   ",\"srs_manifest_sha256\":" + json_string(s.srs_manifest_sha256) +
                   ",\"pair_input_commitment_sha256\":" + json_string(s.pair_input_commitment_sha256) +
                   ",\"source_relation_sha256\":" + json_string(envelope.source_relation_sha256) +
                   ",\"source_score_sha256\":" + json_string(envelope.source_score_sha256) +
                   ",\"canonical_score_source_path\":" + json_string(envelope.canonical_score_source_path) +
                   ",\"canonical_score_source_sha256\":" + json_string(envelope.canonical_score_source_sha256) +
                   ",\"real_input_bundle_sha256\":" + json_string(s.real_input_bundle_sha256) +
                   ",\"real_input_witness_sha256\":" + json_string(s.real_input_witness_sha256) +
                   ",\"real_input_metadata_sha256\":" + json_string(s.real_input_metadata_sha256) +
                   ",\"checkpoint_bundle_sha256\":" + json_string(s.checkpoint_bundle_sha256) +
                   ",\"source_manifest_sha256\":" + json_string(s.input_source_manifest_sha256) + "}";
        }

        std::string verify_receipt_json(const Envelope &envelope, const std::vector<std::uint8_t> &proof_bytes,
                                        double verify_ms, bool accepted, const std::string &reason)
        {
            const auto &s = envelope.statement;
            const auto proof_sha = mechanism::internal::sha256_hex(
                std::string_view(reinterpret_cast<const char *>(proof_bytes.data()), proof_bytes.size()));
            std::string out = "{\"format\":\"zkgat_supplementary_verify_receipt_v1\",\"experiment\":" +
                              json_string(to_string(envelope.experiment)) + ",\"scheme\":" +
                              json_string(to_string(envelope.scheme)) + ",\"scheme_id\":" + json_string(envelope.scheme_id) +
                              ",\"dataset\":" + json_string(s.dataset_id) + ",\"accepted\":" +
                              (accepted ? "true" : "false") + ",\"verify_time_ms\":" + std::to_string(verify_ms) +
                              ",\"proof_size_bytes\":" + std::to_string(proof_bytes.size()) +
                              ",\"proof_sha256\":" + json_string(proof_sha) +
                              ",\"statement_sha256\":" + json_string(envelope.statement_sha256) +
                              ",\"inventory_sha256\":" + json_string(envelope.inventory_sha256) +
                              ",\"security_budget_sha256\":" + json_string(envelope.security_budget_sha256) +
                              ",\"commitment_count\":" + std::to_string(envelope.inventory.commitments.size()) +
                              ",\"opening_group_count\":" + std::to_string(envelope.inventory.openings.size()) +
                              ",\"opening_fold_degree_sum\":" + std::to_string(envelope.inventory.fold_degree_sum) +
                              ",\"fiat_shamir_challenge_count\":" + std::to_string(envelope.inventory.challenge_labels.size()) +
                              ",\"nodes\":" + std::to_string(s.nodes) + ",\"edges\":" + std::to_string(s.edges) +
                              ",\"graphs\":" + std::to_string(s.graphs) + ",\"width\":" + std::to_string(s.width) +
                              ",\"srs_id\":" + json_string(s.srs_id) + ",\"srs_manifest_sha256\":" + json_string(s.srs_manifest_sha256) +
                              ",\"pair_input_commitment_sha256\":" + json_string(s.pair_input_commitment_sha256) +
                              ",\"source_relation_sha256\":" + json_string(envelope.source_relation_sha256) +
                              ",\"source_score_sha256\":" + json_string(envelope.source_score_sha256) +
                              ",\"real_input_bundle_sha256\":" + json_string(s.real_input_bundle_sha256) +
                              ",\"real_input_metadata_sha256\":" + json_string(s.real_input_metadata_sha256);
            if (!accepted)
                out += ",\"rejection_reason\":" + json_string(reason);
            out += "}";
            return out;
        }

        void validate_proof_scheme(const Envelope &envelope, const ProofEnvelope &proof_envelope)
        {
            require(proof_envelope.experiment == to_string(envelope.experiment) &&
                        proof_envelope.scheme == to_string(envelope.scheme) && proof_envelope.scheme_id == envelope.scheme_id &&
                        proof_envelope.statement_sha256 == envelope.statement_sha256 &&
                        proof_envelope.inventory_sha256 == envelope.inventory_sha256 &&
                        proof_envelope.security_budget_sha256 == envelope.security_budget_sha256,
                    "supplementary proof envelope does not match the exact statement/scheme/inventory digests");
        }

        using VerifyCacheRequest = std::tuple<std::string, std::string, std::string, std::string,
                                              std::string, std::size_t, std::string, std::size_t, std::size_t>;
        using VerifyCacheKey = std::pair<VerifyCacheRequest, std::string>;

        struct VerifyCacheEntry
        {
            crypto::KZGKeyPair key;
            std::string authenticated_resource_identity;
            std::string authenticated_manifest_sha256;
            std::string authenticated_srs_id;
            std::size_t authenticated_degree_bound = 0;
        };

        using VerifyKeyCache = std::map<VerifyCacheKey, VerifyCacheEntry>;

        VerifyCacheRequest verify_cache_request(const VerifyOptions &options, const PublicStatement &statement)
        {
            require(statement.edge_domain_size <= (std::numeric_limits<std::size_t>::max() - 14U) / 2U,
                    "supplementary SRS coefficient count overflows size_t");
            const auto srs_root = std::filesystem::canonical(options.srs_path).generic_string();
            const auto required_degree = 2U * statement.edge_domain_size + 14U;
            return {srs_root, "trusted_srs", statement.srs_id, statement.srs_manifest_sha256,
                    "N", statement.node_domain_size, "edge", statement.edge_domain_size, required_degree};
        }

        void run_verify_impl(const VerifyOptions &options, VerifyKeyCache *cache)
        {
            require(!options.proof_path.empty() && !options.statement_path.empty() && !options.srs_path.empty() &&
                        !options.receipt_out.empty(), "supplementary verification requires proof, statement, SRS, and receipt paths");
            validate_verify_receipt_path(options);
            const auto verify_start = Clock::now();
            std::vector<std::uint8_t> proof_bytes;
            std::optional<Envelope> parsed_envelope;
            std::string rejection;
            double srs_load_ms = 0.0;
            try
            {
                const auto statement_bytes = mechanism::internal::read_text_file(options.statement_path, kMaxStatementBytes);
                parsed_envelope = parse_statement_envelope(statement_bytes);
                crypto::KZGKeyPair key;
                const auto load_start = Clock::now();
                if (cache == nullptr)
                {
                    key = load_key(options.srs_path, parsed_envelope->statement);
                    srs_load_ms = elapsed_ms(load_start, Clock::now());
                    validate_statement_key(parsed_envelope->statement, key, parsed_envelope->experiment, parsed_envelope->scheme);
                }
                else
                {
                    const auto request = verify_cache_request(options, parsed_envelope->statement);
                    const auto cached = std::find_if(cache->begin(), cache->end(), [&](const auto &item)
                                                     { return item.first.first == request; });
                    if (cached == cache->end())
                    {
                        key = load_key(options.srs_path, parsed_envelope->statement);
                        srs_load_ms = elapsed_ms(load_start, Clock::now());
                        validate_statement_key(parsed_envelope->statement, key, parsed_envelope->experiment, parsed_envelope->scheme);
                        require(!key.resource_identity.empty() && key.resource_identity == key.pk.resource_identity &&
                                    key.resource_identity == key.vk.resource_identity,
                                "authenticated KZG key resource identity is missing or inconsistent");
                        VerifyCacheEntry entry{key, key.resource_identity, key.manifest.manifest_hash,
                                               key.manifest.srs_id, key.manifest.kzg_assumption_degree_bound};
                        cache->emplace(VerifyCacheKey{request, key.resource_identity}, std::move(entry));
                    }
                    else
                    {
                        key = cached->second.key;
                        require(key.resource_identity == cached->second.authenticated_resource_identity &&
                                    key.manifest.manifest_hash == cached->second.authenticated_manifest_sha256 &&
                                    key.manifest.srs_id == cached->second.authenticated_srs_id &&
                                    key.manifest.kzg_assumption_degree_bound == cached->second.authenticated_degree_bound,
                                "cached authenticated KZG key identity changed during batch verification");
                        validate_statement_key(parsed_envelope->statement, key, parsed_envelope->experiment, parsed_envelope->scheme);
                        srs_load_ms = 0.0;
                    }
                }
                proof_bytes = mechanism::internal::read_binary_file(options.proof_path, kMaxProofBytes);
                const auto proof_envelope = decode_proof_envelope(proof_bytes);
                validate_proof_scheme(*parsed_envelope, proof_envelope);
                auto proof = mechanism::internal::decode_proof(proof_envelope.native_proof_bytes);
                validate_proof_metadata(proof, *parsed_envelope);
                (void)validate_proof_inventory(proof, *parsed_envelope);
                configure_backend("cpu", -1, true);
                crypto::Transcript transcript("zkgat-supplementary-independent-proof-v1");
                bind_transcript(transcript, *parsed_envelope);
                mechanism::internal::ProofVerifyContext context{parsed_envelope->statement, key, transcript, proof, {}};
                const bool accepted = parsed_envelope->experiment == Experiment::Lookup
                                          ? verify_exp2(context, parsed_envelope->scheme)
                                          : verify_exp3(context, parsed_envelope->scheme);
                const auto total_elapsed = elapsed_ms(verify_start, Clock::now());
                const auto verify_elapsed = std::max(0.0, total_elapsed - srs_load_ms);
                const auto receipt = verify_receipt_json(*parsed_envelope, proof_bytes, verify_elapsed, accepted,
                                                         accepted ? std::string{} : "native independent verifier rejected the proof");
                mechanism::internal::write_text_file(options.receipt_out, receipt);
                require(accepted, "supplementary native independent verifier rejected the proof");
            }
            catch (const std::exception &error)
            {
                rejection = error.what();
                if (parsed_envelope.has_value())
                {
                    const auto total_elapsed = elapsed_ms(verify_start, Clock::now());
                    const auto verify_elapsed = std::max(0.0, total_elapsed - srs_load_ms);
                    const auto receipt = verify_receipt_json(*parsed_envelope, proof_bytes, verify_elapsed, false, rejection);
                    mechanism::internal::write_text_file(options.receipt_out, receipt);
                }
                throw;
            }
        }

        struct VerifyBatchRow
        {
            std::string id;
            VerifyOptions options;
            std::filesystem::path log_path;
        };

        std::filesystem::path canonical_existing_path(const std::filesystem::path &path)
        {
            require(!path.empty(), "batch verification manifest contains an empty path");
            return std::filesystem::canonical(path);
        }

        std::filesystem::path canonical_new_file_path(const std::filesystem::path &path)
        {
            require(!path.empty() && path.filename() != "." && path.filename() != "..",
                    "batch verification output path has no file name");
            const auto absolute = path.is_absolute() ? path : std::filesystem::current_path() / path;
            const auto parent = std::filesystem::canonical(absolute.parent_path());
            require(std::filesystem::is_directory(parent), "batch verification output parent is not a directory");
            return (parent / absolute.filename()).lexically_normal();
        }

        std::vector<std::string> split_tabs(const std::string &line)
        {
            std::vector<std::string> fields;
            std::size_t start = 0;
            while (true)
            {
                const auto tab = line.find('\t', start);
                fields.push_back(line.substr(start, tab == std::string::npos ? tab : tab - start));
                if (tab == std::string::npos)
                    break;
                start = tab + 1;
            }
            return fields;
        }

        std::vector<VerifyBatchRow> read_verify_batch(const std::filesystem::path &manifest_path)
        {
            require(!std::filesystem::is_symlink(std::filesystem::symlink_status(manifest_path)),
                    "batch verification manifest must not be a symlink");
            const auto manifest = canonical_existing_path(manifest_path);
            require(std::filesystem::is_regular_file(manifest) && !std::filesystem::is_symlink(manifest),
                    "batch verification manifest must be a regular non-symlink file");
            const auto bytes = std::filesystem::file_size(manifest);
            require(bytes <= (16U << 20U), "batch verification manifest exceeds the 16 MiB limit");
            std::ifstream input(manifest, std::ios::binary);
            require(static_cast<bool>(input), "cannot open batch verification manifest");
            std::vector<VerifyBatchRow> rows;
            std::set<std::string> ids;
            std::string line;
            std::size_t line_number = 0;
            while (std::getline(input, line))
            {
                ++line_number;
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                require(!line.empty(), "batch verification manifest contains a blank line");
                const auto fields = split_tabs(line);
                require(fields.size() == 6, "batch manifest line " + std::to_string(line_number) + " must have six tab-separated fields");
                for (const auto &field : fields)
                    require(!field.empty(), "batch manifest line " + std::to_string(line_number) + " contains an empty field");
                const auto &id = fields[0];
                require(std::all_of(id.begin(), id.end(), [](unsigned char c)
                                    { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                             (c >= '0' && c <= '9') || c == '_' || c == '-'; }),
                        "batch case id must contain only ASCII letters, digits, underscore, or hyphen");
                require(ids.insert(id).second, "batch verification case id is duplicated: " + id);
                VerifyBatchRow row;
                row.id = id;
                row.options.proof_path = fields[1];
                row.options.statement_path = fields[2];
                row.options.srs_path = fields[3];
                row.options.receipt_out = fields[4];
                row.log_path = fields[5];
                rows.push_back(std::move(row));
            }
            require(input.eof(), "failed while reading batch verification manifest");
            require(!rows.empty(), "batch verification manifest contains no cases");
            require(rows.size() <= 1000U, "batch verification manifest exceeds the 1000-case safety limit");

            const auto root = supplementary_output_root();
            require(is_within(manifest, root), "batch verification manifest must remain inside src/supplementary_experiments");
            std::set<std::filesystem::path> output_paths;
            std::set<std::filesystem::path> input_paths;
            struct CanonicalRowPaths
            {
                std::filesystem::path proof;
                std::filesystem::path statement;
                std::filesystem::path srs;
                std::filesystem::path receipt;
                std::filesystem::path log;
            };
            std::vector<CanonicalRowPaths> canonical_rows;
            canonical_rows.reserve(rows.size());
            for (const auto &row : rows)
            {
                CanonicalRowPaths paths{canonical_existing_path(row.options.proof_path),
                                        canonical_existing_path(row.options.statement_path),
                                        canonical_existing_path(row.options.srs_path),
                                        canonical_new_file_path(row.options.receipt_out),
                                        canonical_new_file_path(row.log_path)};
                require(std::filesystem::is_regular_file(paths.proof) && std::filesystem::is_regular_file(paths.statement) &&
                            std::filesystem::is_directory(paths.srs),
                        "batch proof/statement must be files and SRS must be a directory");
                require(is_within(paths.receipt, root) && is_within(paths.log, root),
                        "batch receipt and log outputs must remain inside src/supplementary_experiments");
                require(paths.receipt != paths.log, "batch receipt and log outputs must be distinct");
                require(!std::filesystem::exists(paths.receipt) && !std::filesystem::is_symlink(paths.receipt) &&
                            !std::filesystem::exists(paths.log) && !std::filesystem::is_symlink(paths.log),
                        "batch verification refuses to overwrite an existing receipt or log");
                require(!is_within(paths.receipt, paths.srs) && !is_within(paths.log, paths.srs),
                        "batch outputs must not be placed inside the SRS directory");
                const auto receipt_parent = std::filesystem::canonical(paths.receipt.parent_path());
                const auto log_parent = std::filesystem::canonical(paths.log.parent_path());
                require(receipt_parent == paths.receipt.parent_path() && log_parent == paths.log.parent_path(),
                        "batch output parent directories must not be symlinks");
                input_paths.insert(paths.proof);
                input_paths.insert(paths.statement);
                input_paths.insert(paths.srs);
                output_paths.insert(paths.receipt);
                output_paths.insert(paths.log);
                canonical_rows.push_back(std::move(paths));
            }
            require(output_paths.size() == rows.size() * 2U, "batch output paths collide after canonicalization");
            require(std::none_of(output_paths.begin(), output_paths.end(), [&](const auto &output)
                                 { return input_paths.contains(output); }),
                    "batch receipt or log path aliases a proof, statement, or SRS input");
            const auto canonical_manifest = std::filesystem::canonical(manifest);
            require(!output_paths.contains(canonical_manifest), "batch output path aliases its manifest");
            return rows;
        }

        class VerifyCaseLog
        {
        public:
            explicit VerifyCaseLog(const std::filesystem::path &path) : stream_(path, std::ios::binary | std::ios::out)
            {
                require(static_cast<bool>(stream_), "cannot create unique batch verification case log");
                old_cout_ = std::cout.rdbuf(stream_.rdbuf());
                old_cerr_ = std::cerr.rdbuf(stream_.rdbuf());
                old_clog_ = std::clog.rdbuf(stream_.rdbuf());
            }

            VerifyCaseLog(const VerifyCaseLog &) = delete;
            VerifyCaseLog &operator=(const VerifyCaseLog &) = delete;

            ~VerifyCaseLog()
            {
                std::cout.flush();
                std::cerr.flush();
                std::clog.flush();
                std::cout.rdbuf(old_cout_);
                std::cerr.rdbuf(old_cerr_);
                std::clog.rdbuf(old_clog_);
                stream_.flush();
            }

        private:
            std::ofstream stream_;
            std::streambuf *old_cout_ = nullptr;
            std::streambuf *old_cerr_ = nullptr;
            std::streambuf *old_clog_ = nullptr;
        };
    }

    std::string to_string(Experiment value)
    {
        switch (value)
        {
        case Experiment::Lookup:
            return "lookup";
        case Experiment::Neighborhood:
            return "neighborhood";
        }
        throw std::invalid_argument("unknown supplementary experiment enum");
    }

    std::string to_string(Scheme value)
    {
        switch (value)
        {
        case Scheme::DirectLookup:
            return "direct_lookup";
        case Scheme::MultiColumnLookup:
            return "multi_column_lookup";
        case Scheme::FeatureFolding:
            return "feature_folding";
        case Scheme::IndependentVerification:
            return "independent_verification";
        case Scheme::IndependentBatchedKzg:
            return "independent_batched_kzg";
        case Scheme::SharedNeighborhood:
            return "shared_neighborhood";
        }
        throw std::invalid_argument("unknown supplementary scheme enum");
    }

    Experiment parse_experiment(const std::string &value)
    {
        if (value == "lookup")
            return Experiment::Lookup;
        if (value == "neighborhood")
            return Experiment::Neighborhood;
        throw std::invalid_argument("experiment must be lookup or neighborhood");
    }

    Scheme parse_scheme(const std::string &value)
    {
        if (value == "direct_lookup")
            return Scheme::DirectLookup;
        if (value == "multi_column_lookup")
            return Scheme::MultiColumnLookup;
        if (value == "feature_folding")
            return Scheme::FeatureFolding;
        if (value == "independent_verification")
            return Scheme::IndependentVerification;
        if (value == "independent_batched_kzg")
            return Scheme::IndependentBatchedKzg;
        if (value == "shared_neighborhood")
            return Scheme::SharedNeighborhood;
        throw std::invalid_argument("unknown supplementary scheme");
    }

    void run_prepare_score_source(const ScoreSourceOptions &options)
    {
        const auto start = Clock::now();
        const auto root = supplementary_output_root();
        const auto output = canonical_output_path(options.output_path);
        const auto receipt_path = canonical_output_path(options.receipt_out);
        require(is_within(output, root) && is_within(receipt_path, root) && output != receipt_path,
                "canonical score source outputs must be distinct paths inside src/supplementary_experiments");
        for (const auto &path : {output, receipt_path})
        {
            std::error_code error;
            const auto status = std::filesystem::symlink_status(path, error);
            if (!error && std::filesystem::exists(status))
                require(std::filesystem::is_regular_file(status) && !std::filesystem::is_symlink(status),
                        "canonical score source output path exists but is not a regular non-symlink file");
        }
        auto sidecar = produce_score_source(options);
        std::error_code executable_error;
        const auto executable_link = std::filesystem::read_symlink("/proc/self/exe", executable_error);
        require(!executable_error, "cannot identify the canonical score-source producer executable");
        const auto executable = std::filesystem::weakly_canonical(executable_link);
        require(is_within(executable, root),
                "canonical score-source producer executable must be inside src/supplementary_experiments");
        sidecar.producer_binary_sha256 = sha256_path(executable);
        const auto bytes = encode_score_source_sidecar(sidecar);
        const auto sidecar_sha256 = mechanism::internal::sha256_hex(
            std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size()));
        std::filesystem::create_directories(output.parent_path());
        std::filesystem::create_directories(receipt_path.parent_path());
        mechanism::internal::write_binary_file(output.string(), bytes);
        const auto output_relative = output.lexically_relative(root).generic_string();
        const auto executable_relative = executable.lexically_relative(root).generic_string();
        const auto generation_ms = elapsed_ms(start, Clock::now());
        const auto receipt = "{\"schema\":\"zkgat_supplementary_canonical_score_source_v1\",\"status\":\"prepared\",\"dataset\":" +
                             json_string(sidecar.dataset) + ",\"canonical_score_source_path\":" + json_string(output_relative) +
                             ",\"canonical_score_source_sha256\":" + json_string(sidecar_sha256) +
                             ",\"canonical_score_source_size_bytes\":" + std::to_string(bytes.size()) +
                             ",\"input_bundle_sha256\":" + json_string(sidecar.input_bundle_sha256) +
                             ",\"input_metadata_sha256\":" + json_string(sidecar.input_metadata_sha256) +
                             ",\"input_witness_sha256\":" + json_string(sidecar.input_witness_sha256) +
                             ",\"config_sha256\":" + json_string(sidecar.config_sha256) +
                             ",\"checkpoint_bundle_sha256\":" + json_string(sidecar.checkpoint_bundle_sha256) +
                             ",\"source_manifest_sha256\":" + json_string(sidecar.source_manifest_sha256) +
                             ",\"nodes\":" + std::to_string(sidecar.nodes) + ",\"edges\":" + std::to_string(sidecar.edges) +
                             ",\"graphs\":" + std::to_string(sidecar.graphs) + ",\"width\":" + std::to_string(sidecar.width) +
                             ",\"node_ptr\":" + json_array(sidecar.node_ptr, [](auto value) { return std::to_string(value); }) +
                             ",\"edge_ptr\":" + json_array(sidecar.edge_ptr, [](auto value) { return std::to_string(value); }) +
                             ",\"pointer_topology_sha256\":" + json_string(sidecar.pointer_topology_sha256) +
                             ",\"h_prime_sha256\":" + json_string(sidecar.h_prime_sha256) +
                             ",\"source_score_sha256\":" + json_string(sidecar.source_score_sha256) +
                             ",\"score_array_count\":" + std::to_string(sidecar.scores.size()) +
                             ",\"score_array_sha256\":" + json_string(sidecar.score_array_sha256) +
                             ",\"producer_id\":" + json_string(sidecar.producer_id) +
                             ",\"producer_binary_path\":" + json_string(executable_relative) +
                             ",\"producer_binary_sha256\":" + json_string(sidecar.producer_binary_sha256) +
                             ",\"generation_time_ms\":" + std::to_string(generation_ms) + "}\n";
        mechanism::internal::write_text_file(receipt_path.string(), receipt);
    }

    void run_prove(const RunOptions &options)
    {
        validate_paths(options);
        if ((options.experiment == Experiment::Lookup &&
             options.scheme != Scheme::DirectLookup && options.scheme != Scheme::MultiColumnLookup && options.scheme != Scheme::FeatureFolding) ||
            (options.experiment == Experiment::Neighborhood &&
             options.scheme != Scheme::IndependentVerification && options.scheme != Scheme::IndependentBatchedKzg &&
             options.scheme != Scheme::SharedNeighborhood))
            throw std::runtime_error("supplementary experiment/scheme selection is inconsistent");
        require(options.backend == "cuda", "formal real-graph supplementary proving is CUDA-only");
        configure_backend(options.backend, options.device, false);

        const auto raw = std::filesystem::symlink_status(options.real_input_path);
        const auto meta = std::filesystem::symlink_status(options.real_input_metadata_path);
        require(std::filesystem::is_regular_file(raw) && !std::filesystem::is_symlink(raw) &&
                    std::filesystem::is_regular_file(meta) && !std::filesystem::is_symlink(meta),
                "supplementary real input must be regular and non-symlinked");
        auto input = mechanism::internal::read_real_mechanism_input(options.real_input_path);
        validate_real_metadata(input, options.real_input_path, options.real_input_metadata_path);
        if (!options.dataset_id.empty())
            require(input.dataset == options.dataset_id, "prepared real input dataset does not match the requested dataset id");
        std::string score_source_file_sha256;
        const auto score_source = load_score_source_sidecar(options.score_source_path, input, score_source_file_sha256);
        const auto *catalog = mechanism::internal::registered_real_dataset_catalog(input.dataset);
        require(catalog != nullptr, "prepared real input has no registered trusted SRS catalog entry");
        const auto mechanism_kind = options.experiment == Experiment::Lookup ? Mechanism::FeatureFolding : Mechanism::SharedNeighborhood;
        const auto source_relation_sha256 =
            mechanism::internal::real_mechanism_relation_digest(input, mechanism_kind, 8);
        const auto source_score_sha256 = canonical_source_score_sha256(input);
        const auto key = crypto::KZG::load_keys_for_domains(options.srs_path.string(), "trusted_srs", std::string(catalog->srs_id),
                                                            {{"N", catalog->node_domain_size}, {"edge", catalog->edge_domain_size}},
                                                            2U * catalog->edge_domain_size + 14U);
        const auto statement = make_statement(options, key, input, source_relation_sha256, source_score_sha256);
        validate_statement_key(statement, key, options.experiment, options.scheme);
        const auto scheme_id = scheme_id_for(options.experiment, options.scheme);
        const auto inventory = inventory_for(statement, options.experiment, options.scheme);
        validate_inventory(inventory);
        const auto inventory_bytes = inventory_json(inventory);
        const auto security_bytes = security_budget_json(statement, options.experiment, options.scheme, inventory);
        Envelope envelope;
        envelope.experiment = options.experiment;
        envelope.scheme = options.scheme;
        envelope.scheme_id = scheme_id;
        envelope.source_relation_sha256 = source_relation_sha256;
        envelope.source_score_sha256 = source_score_sha256;
        envelope.canonical_score_source_path =
            canonical_output_path(options.score_source_path).lexically_relative(supplementary_output_root()).generic_string();
        envelope.canonical_score_source_sha256 = score_source_file_sha256;
        envelope.statement = statement;
        envelope.inventory = inventory;
        envelope.native_statement_json = statement.canonical_json();
        envelope.native_statement_sha256 = mechanism::internal::sha256_hex(envelope.native_statement_json);
        envelope.inventory_json = inventory_bytes;
        envelope.security_budget_json = security_bytes;
        envelope.inventory_sha256 = mechanism::internal::sha256_hex(inventory_bytes);
        envelope.security_budget_sha256 = mechanism::internal::sha256_hex(security_bytes);
        envelope.bytes = make_statement_envelope(options.experiment, options.scheme, scheme_id, statement,
                                                 source_relation_sha256, source_score_sha256,
                                                 inventory_bytes, security_bytes);
        envelope.statement_sha256 = mechanism::internal::sha256_hex(envelope.bytes);

        MechanismProof proof;
        initialize_proof_metadata(envelope, proof);
        crypto::Transcript transcript("zkgat-supplementary-independent-proof-v1");
        bind_transcript(transcript, envelope);
        std::vector<std::uint8_t> seed;
        if (!options.witness_seed_file.empty())
            seed = mechanism::internal::read_binary_file(options.witness_seed_file, 1U << 20U);
        double commitment_ms = 0.0;
        const auto cuda_kernels_before = algebra::cuda_kernel_invocation_count();
        const auto proof_start = Clock::now();
        mechanism::internal::ProofBuildContext context{statement, key, transcript, seed, proof, commitment_ms, {}, &input};
        if (options.experiment == Experiment::Lookup)
            prove_exp2(context, options.scheme);
        else
            prove_exp3(context, options.scheme);
        (void)validate_proof_inventory(proof, envelope);
        validate_proof_metadata(proof, envelope);
        const auto native_bytes = mechanism::internal::encode_proof(proof);
        const auto proof_bytes = encode_proof_envelope(envelope, native_bytes);
        const auto prove_elapsed = elapsed_ms(proof_start, Clock::now());
        const auto cuda_kernels_after = algebra::cuda_kernel_invocation_count();
        require(cuda_kernels_after >= cuda_kernels_before, "supplementary CUDA kernel counter moved backwards");
        const auto actual_cuda = cuda_kernels_after > cuda_kernels_before;
        require(actual_cuda, "CUDA proving was requested but no CUDA cryptographic kernel executed");
        mechanism::internal::write_text_file(options.statement_out, envelope.bytes);
        mechanism::internal::write_binary_file(options.proof_out, proof_bytes);
        const auto receipt = prove_receipt_json(options, envelope, proof_bytes, commitment_ms,
                                                std::max(0.0, prove_elapsed - commitment_ms), actual_cuda);
        mechanism::internal::write_text_file(options.receipt_out, receipt);
    }

    void run_verify(const VerifyOptions &options)
    {
        run_verify_impl(options, nullptr);
    }

    void run_verify_batch(const VerifyBatchOptions &options)
    {
        require(!options.manifest_path.empty(), "batch verification requires a manifest path");
        const auto rows = read_verify_batch(options.manifest_path);
        VerifyKeyCache cache;
        std::size_t accepted_count = 0;
        std::size_t rejected_count = 0;
        for (const auto &row : rows)
        {
            bool returned = false;
            std::string error_text;
            {
                VerifyCaseLog log(row.log_path);
                std::cout << "CASE_ID=" << row.id << "\n";
                try
                {
                    run_verify_impl(row.options, &cache);
                    returned = true;
                    std::cout << "VERIFY_FUNCTION_RETURN=normal\n";
                }
                catch (const std::exception &error)
                {
                    error_text = error.what();
                    std::cerr << "VERIFY_FUNCTION_EXCEPTION=" << error_text << "\n";
                }
                catch (...)
                {
                    error_text = "non-standard exception from run_verify_impl";
                    std::cerr << "VERIFY_FUNCTION_EXCEPTION=" << error_text << "\n";
                }
                std::cout << "CASE_RESULT=" << (returned ? "returned" : "exception") << "\n";
            }
            if (returned)
            {
                ++accepted_count;
                std::cout << "BATCH_CASE\t" << row.id << "\tRETURNED\tCASE_RETURN_CODE=0\n";
            }
            else
            {
                ++rejected_count;
                std::cout << "BATCH_CASE\t" << row.id << "\tEXCEPTION\tCASE_RETURN_CODE=2\tERROR=" << error_text << "\n";
            }
        }
        std::cout << "BATCH_COMPLETE\tcases=" << rows.size() << "\treturned=" << accepted_count
                  << "\texception=" << rejected_count << "\tprocess_exit_code=0\n";
    }
}
