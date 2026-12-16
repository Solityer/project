#include "mechanism/codec.hpp"
#include "mechanism/real_input.hpp"

#include <algorithm>
#include <array>
#include <iostream>

namespace
{
    using namespace gatzk;
    using namespace gatzk::mechanism;
    using algebra::FieldElement;

    void require(bool passed, const char *message)
    {
        if (!passed)
            throw std::runtime_error(message);
    }

    crypto::KZGKeyPair test_key(const PublicStatement &s)
    {
        const std::array domains{algebra::RootOfUnityDomain::create(s.node_domain, s.node_domain_size),
                                 algebra::RootOfUnityDomain::create(s.edge_domain, s.edge_domain_size)};
        auto tau = FieldElement::zero();
        while (tau.is_zero() || domains[0]->zero_polynomial_eval(tau).is_zero() || domains[1]->zero_polynomial_eval(tau).is_zero())
        {
            mcl::Fr sample;
            sample.setByCSPRNG();
            tau = FieldElement::from_native(sample);
        }
        crypto::KZGKeyPair key;
        key.pk.degree_bound = key.vk.degree_bound = s.parent_srs_degree_bound;
        mcl::bn::hashAndMapToG1(key.g1_generator.value, "Cora integer SN test G1");
        mcl::bn::hashAndMapToG2(key.g2_one.value, "Cora integer SN test G2");
        key.pk.g1_generator = key.vk.g1_generator = key.g1_generator;
        key.vk.g2_one = key.g2_one;
        key.g2_tau = key.vk.g2_tau = crypto::g2_mul(key.g2_one, tau);
        key.g2_one_prepared = key.vk.g2_one_prepared = std::make_shared<crypto::PreparedG2>(crypto::prepare_g2(key.vk.g2_one));
        key.g2_tau_prepared = key.vk.g2_tau_prepared = std::make_shared<crypto::PreparedG2>(crypto::prepare_g2(key.vk.g2_tau));
        std::vector<FieldElement> powers(s.parent_srs_degree_bound + 1, FieldElement::one());
        for (std::size_t i = 1; i < powers.size(); ++i)
            powers[i] = powers[i - 1] * tau;
        key.pk.powers_g1 = std::make_shared<std::vector<crypto::G1Point>>(crypto::g1_mul_same_base_batch(key.g1_generator, powers));
        for (const auto &domain : domains)
            key.pk.lagrange_srs_by_domain.emplace(domain->name, std::make_shared<std::vector<crypto::G1Point>>(
                crypto::g1_mul_same_base_batch(key.g1_generator, domain->barycentric_weights(tau))));
        return key;
    }

    crypto::Transcript transcript(const PublicStatement &s)
    {
        crypto::Transcript t("Cora integer SN module acceptance");
        t.absorb_text("layout", s.mechanism_schema_id);
        t.absorb_text("budget", s.security_budget_ledger_sha256);
        return t;
    }

    bool verify(const PublicStatement &s, const MechanismProof &proof, const crypto::KZGKeyPair &key)
    {
        auto t = transcript(s);
        internal::ProofVerifyContext context{s, key, t, proof, {}};
        return internal::verify_shared_neighborhood(context);
    }

    void check(PublicStatement s, const internal::RealMechanismInput &input, const crypto::KZGKeyPair &pk, const crypto::KZGKeyPair &vk)
    {
        s.mechanism_schema_id = internal::compute_mechanism_schema_id(s);
        s.security_budget_ledger_sha256 = internal::compute_security_budget_ledger_sha256(s);
        auto t = transcript(s);
        double commitment_ms = 0.0;
        const std::vector<std::uint8_t> no_seed;
        MechanismProof proof;
        proof.mechanism = s.mechanism;
        proof.variant = s.variant;
        internal::ProofBuildContext context{s, pk, t, no_seed, proof, commitment_ms, {}, &input};
        internal::prove_shared_neighborhood(context);
        const auto parsed = internal::decode_proof(internal::encode_proof(proof));

        std::vector<std::string> commitments, groups;
        for (const auto &record : parsed.commitments)
            commitments.push_back(record.label);
        for (const auto &group : parsed.opening_groups)
            groups.push_back(group.label);
        require(commitments == internal::shared_neighborhood_commitment_labels(s), "Cora SN commitment inventory differs");
        require(groups == internal::shared_neighborhood_opening_group_labels(s), "Cora SN opening inventory differs");
        require(verify(s, parsed, vk), "independent Cora SN module verification failed");

        auto changed_opening = parsed;
        const auto map = std::find_if(changed_opening.opening_groups.begin(), changed_opening.opening_groups.end(),
            [](const OpeningGroup &group) { return group.label == "sn/map/zeta"; });
        require(map != changed_opening.opening_groups.end(), "Cora SN omitted the source mapping opening");
        const auto query = std::find(map->commitment_labels.begin(), map->commitment_labels.end(), "sn/P_star_edge");
        require(query != map->commitment_labels.end(), "Cora SN omitted the opened mapped source");
        map->values.at(query - map->commitment_labels.begin()) += FieldElement::one();
        require(!verify(s, changed_opening, vk), "integer SN accepted a changed Cora source opening");
        if (internal::materializes_integer_edge_projection(s.variant))
        {
            const auto coordinate = std::find(map->commitment_labels.begin(), map->commitment_labels.end(),
                                              "sn/P_edge/" + std::to_string(s.width - 1));
            require(coordinate != map->commitment_labels.end(), "unfolded Cora SN omitted its final edge coordinate");
            map->values.at(query - map->commitment_labels.begin()) -= FieldElement::one();
            map->values.at(coordinate - map->commitment_labels.begin()) += FieldElement::one();
            require(!verify(s, changed_opening, vk), "unfolded Cora SN accepted an altered final coordinate");
        }
        auto bad_endpoint = parsed;
        const auto endpoint = std::find_if(bad_endpoint.opening_groups.begin(), bad_endpoint.opening_groups.end(),
            [](const OpeningGroup &group) { return group.label == "sn/map/at_one"; });
        require(endpoint != bad_endpoint.opening_groups.end(), "Cora SN omitted the common endpoint claim");
        endpoint->values.front() = FieldElement::one();
        require(!verify(s, bad_endpoint, vk), "integer SN accepted a nonzero Cora endpoint");

        auto wrong_denominator = input;
        wrong_denominator.witness.sum.front() += FieldElement::one();
        auto bad_transcript = transcript(s);
        MechanismProof bad_proof;
        internal::ProofBuildContext bad_context{s, pk, bad_transcript, no_seed, bad_proof, commitment_ms, {}, &wrong_denominator};
        bool rejected = false;
        try
        {
            internal::prove_shared_neighborhood(bad_context);
        }
        catch (const std::runtime_error &error)
        {
            rejected = std::string_view(error.what()).find("/Q_group_terminal") != std::string_view::npos;
        }
        require(rejected, "integer SN did not reject a changed Cora denominator through its group terminal constraint");
        std::cout << to_string(s.variant) << " Cora SN proof accepted with three negative cases rejected\n";
    }
}

int main(int argc, char **argv)
{
    try
    {
        require(argc == 2, "usage: check_cora_integer_sn <prepared complete Cora mechanism bundle>");
        const auto input = internal::read_real_mechanism_input(argv[1]);
        const auto &w = input.witness;
        require(input.dataset == "cora" && w.node_count == 2708 && w.edge_count == 13264 && w.width == 8 &&
                w.node_ptr.size() == 2 && w.edge_ptr.size() == 2, "expected complete registered Cora graph and first width-eight head");
        PublicStatement s;
        s.mechanism = Mechanism::SharedNeighborhood;
        s.variant = Variant::IntegerShared;
        s.nodes = w.node_count;
        s.edges = w.edge_count;
        s.width = w.width;
        s.graphs = 1;
        s.node_domain_size = 4096;
        s.edge_domain_size = 32768;
        s.parent_srs_degree_bound = 2 * s.edge_domain_size + 16;
        s.node_ptr.assign(w.node_ptr.begin(), w.node_ptr.end());
        s.edge_ptr.assign(w.edge_ptr.begin(), w.edge_ptr.end());
        for (std::size_t row = 0; row < w.edge_count; ++row)
            s.topology.push_back({0, w.edge_src_indices[row], w.edge_dst_indices[row]});
        const auto key = test_key(s);
        crypto::KZGKeyPair public_key;
        public_key.vk = key.vk;
        check(s, input, key, public_key);
        s.variant = Variant::IntegerSeparate;
        check(s, input, key, public_key);
        s.variant = Variant::IntegerSharedUnfolded;
        s.width = 3;
        check(s, input, key, public_key);
        s.width = 8;
        s.variant = Variant::IntegerCoordinateLogUp;
        check(s, input, key, public_key);
        s.variant = Variant::IntegerTupleLogUp;
        check(s, input, key, public_key);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
